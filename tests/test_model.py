import torch

from src import model as model_module


def test_load_primary_model_passes_token_to_hugging_face(monkeypatch):
    observed = {}

    class FakeModel:
        def eval(self):
            observed["eval_called"] = True
            return self

    tokenizer = object()
    model = FakeModel()

    def fake_tokenizer_from_pretrained(model_id, revision, token):
        observed["tokenizer"] = (model_id, revision, token)
        return tokenizer

    def fake_model_from_pretrained(model_id, revision, dtype, token):
        observed["model"] = (model_id, revision, dtype, token)
        return model

    monkeypatch.setattr(
        model_module.AutoTokenizer,
        "from_pretrained",
        fake_tokenizer_from_pretrained,
    )
    monkeypatch.setattr(
        model_module.AutoModelForCausalLM,
        "from_pretrained",
        fake_model_from_pretrained,
    )

    loaded_tokenizer, loaded_model = model_module.load_primary_model(
        "org/model",
        "revision-hash",
        dtype=torch.float32,
        token="test-token",
    )

    assert loaded_tokenizer is tokenizer
    assert loaded_model is model
    assert observed["tokenizer"] == ("org/model", "revision-hash", "test-token")
    assert observed["model"] == (
        "org/model",
        "revision-hash",
        torch.float32,
        "test-token",
    )
    assert observed["eval_called"]
