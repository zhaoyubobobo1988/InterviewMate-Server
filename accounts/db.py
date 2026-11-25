"""Row retrieval with the cursor scoped to the current account transaction."""


async def fetch_one(connection, query, params=None):
    async with connection.cursor() as cursor:
        await cursor.execute(query, params)
        return await cursor.fetchone()


async def fetch_all(connection, query, params=None):
    async with connection.cursor() as cursor:
        await cursor.execute(query, params)
        return await cursor.fetchall()
