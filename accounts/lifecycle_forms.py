from django import forms


class VerifiedActionForm(forms.Form):
    identity_verified = forms.BooleanField(label="我已人工核实申请人的身份")
    reason = forms.CharField(
        label="操作原因", max_length=500, widget=forms.Textarea(attrs={"rows": 3}),
        help_text="填写处理依据，请勿填写密码、证件号码或联系方式。",
    )


class TemporaryPasswordForm(VerifiedActionForm):
    temporary_password = forms.CharField(
        label="临时密码", strip=False, max_length=16,
        widget=forms.PasswordInput(attrs={"autocomplete": "new-password"}),
    )
