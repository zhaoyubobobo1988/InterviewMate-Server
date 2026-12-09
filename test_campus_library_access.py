"""Campus deployment overlay and plain Retrieval. Synthetic gateway and model faults only."""
import asyncio
import importlib.util
import json
import os
from unittest.mock import patch
import sys
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from rag import service as base
from rag.models import RagQuery, Source, ModelUnavailable
from rag.scheduler import RagScheduler
from rag_gateway import RagGateway

PHASE4 = Path(__file__).parent / 'deploy' / 'phase4'
sys.path.insert(0, str(PHASE4 / 'telemetry'))
# The Linux telemetry hook is not available on Windows. These tests do not fork.
with patch.object(os, 'register_at_fork', getattr(os, 'register_at_fork', lambda **kwargs: None), create=True):
    from deploy.phase4.apps.answer import answer_worker as campus

spec = importlib.util.spec_from_file_location('rag.phase4_service', PHASE4 / 'apps/retrieval/service.py')
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)
sys.path.pop(0)


class Fixture:
    def __init__(self, case):
        self.case = case
        self.calls = []
        self.rev = uuid4()
        self.generation = 'generation-2'

    async def library(self, user):
        assert user == 'owner'
        return {'knowledge_version': self.generation, 'ready': self.case != 'blocked',
                'documents': [{'active_revision_id': self.rev}]}

    async def embed(self, texts, *, query):
        self.calls.append('embed')
        return [[1.0]]

    async def nearest(self, user, vector):
        assert user == 'owner'
        return [1]

    async def rerank(self, query, rows, score):
        self.calls.append('rerank')
        if self.case == 'replace_during_rerank':
            self.generation = 'generation-3'
        if self.case == 'no_match':
            return []
        if self.case == 'rerank_down':
            raise ModelUnavailable('synthetic reranker failure')
        return [Source(document_id=uuid4(), revision_id=self.rev, chunk_id=uuid4(), filename='test.md',
                       section_title='test', chunk_index=0, content='合成证据', kind='reference', score=0.95)]


@pytest.mark.parametrize('module', [base, overlay])
@pytest.mark.parametrize('case,reason', [('stale', 'knowledge_changed'), ('blocked', 'knowledge_not_ready'),
    ('replace_during_rerank', 'knowledge_changed'), ('no_match','no_evidence'), ('ready','grounded')])
def test_version_gate(module, case, reason):
    fixture = Fixture(case)
    engine = module.RagRuntime(fixture, fixture, RagScheduler(capacity=2,pipelines=1,embedding=1,reranking=1),0.6)
    query = RagQuery(question='合成问题',request_id='test',knowledge_version='old' if case=='stale' else 'generation-2')
    result = asyncio.run(engine.retrieve('owner',query))
    assert result['reason'] == reason
    assert bool(result['sources']) == (reason == 'grounded')
    assert fixture.calls == ([] if case in {'blocked','stale'} else ['embed','rerank'])


@pytest.mark.parametrize('case,reason', [('off',None), ('stale','knowledge_changed'), ('ready','grounded'),
    ('rerank_down','rag_unavailable'), ('retrieval_down','rag_unavailable'), ('timeout','rag_timeout')])
def test_phase4_sse(case, reason, monkeypatch):
    class Model:
        ready = True
        model = 'synthetic'
        async def iter_deltas(self, messages):
            prompt = json.loads(messages[1]['content'])
            assert prompt['style']['preference'] == '简短'
            assert ('合成证据' in messages[1]['content']) == (case=='ready')
            yield '合成回答'

    async def exercise():
        fixture = Fixture(case)
        calls = []
        engine = overlay.RagRuntime(fixture, fixture, RagScheduler(capacity=2,pipelines=1,embedding=1,reranking=1),0.6)
        async def internal(request):
            calls.append(request.url.path)
            assert request.headers['X-InterviewMate-User'] == 'owner'
            if case == 'retrieval_down':
                raise httpx.ConnectError('offline')
            if case == 'timeout':
                await asyncio.sleep(1)
            query = RagQuery.model_validate_json(request.content)
            try:
                result = await engine.retrieve('owner',query)
            except ModelUnavailable:
                return httpx.Response(503,json={'detail':{'code':'model_unavailable'}})
            result['sources'] = [s.model_dump(mode='json') for s in result['sources']]
            return httpx.Response(200,json=result)

        async with httpx.AsyncClient(transport=httpx.MockTransport(internal),base_url='http://isolated') as gateway:
            app = campus.app
            monkeypatch.setitem(app.dependency_overrides,campus.authenticate_interview,lambda:'owner')
            monkeypatch.setattr(app.state,'answers',Model(),raising=False)
            monkeypatch.setattr(app.state,'capacity',campus.AnswerCapacity(1,1,1),raising=False)
            monkeypatch.setattr(app.state,'rag',RagGateway(gateway,'fixture'),raising=False)
            monkeypatch.setattr(campus,'begin_capture',lambda *a, **kw: None)
            if case == 'timeout':
                monkeypatch.setenv('RAG_RETRIEVAL_TIMEOUT_SECONDS','0.02')
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                payload = {'settings':{'systemPrompt':'简短','styleName':'测试'},'question':'合成问题','question_id':'q'}
                url = '/v1/answers/stream'
                for invalid in ({'contextId':'old'},{'knowledge_mode':'server'},{'knowledge_mode':'local'}):
                    assert (await client.post(url,json={**payload,**invalid})).status_code==422
                if case != 'off':
                    payload.update(knowledge_mode='server',knowledge_version='old' if case=='stale' else 'generation-2')
                response = await client.post(url,json=payload)
                assert response.status_code == 200, response.text
                events = [json.loads(s[5:]) for s in response.text.splitlines() if s.startswith('data:')]
                assert events[-1]['type']=='done' and any(e.get('delta')=='合成回答' for e in events)
                knowledge = next(e for e in events if e['type']=='knowledge')
                assert knowledge.get('reason') == reason
                assert bool(knowledge['sources']) == (case=='ready')
                assert knowledge['enabled'] == (case!='off')
                assert calls == ([] if case=='off' else ['/internal/retrieve'])
    asyncio.run(exercise())
