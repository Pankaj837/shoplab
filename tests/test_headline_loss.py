"""The memory-saving loss used to fine-tune the headline writer must equal the ordinary one."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_headline_loss_equals_the_ordinary_loss_and_gradient():
    from src.reviewlens.transformer_ft import headline_loss
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    model = transformers.Qwen2ForCausalLM(config)
    ids = torch.randint(0, 50, (3, 20))
    att, lab = torch.ones_like(ids), ids.clone()
    for row, (start, end) in enumerate([(15, 20), (9, 14), (12, 18)]):         # headline positions; padding after the end
        lab[row, :start] = lab[row, end:] = -100
        att[row, end:] = 0

    def loss_and_gradient(loss):
        model.zero_grad()
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten() for p in model.parameters()])

    usual, usual_grad = loss_and_gradient(model(input_ids=ids, attention_mask=att, labels=lab).loss)
    ours, our_grad = loss_and_gradient(headline_loss(model, ids, att, lab))
    assert ours == pytest.approx(usual, rel=1e-5)
    assert torch.allclose(our_grad, usual_grad, atol=1e-6)
