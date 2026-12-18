import pytest

from photon_adapter.train_icae import main


@pytest.mark.parametrize("args", [
    ["--sinkhorn-ot-weight", "nan"],
    ["--sinkhorn-ot-weight", "-0.01"],
    ["--sinkhorn-ot-weight", "1.01"],
    ["--sinkhorn-ot-weight", "0.2", "--device", "cuda"],
    ["--sinkhorn-ot-weight", "0.2", "--dtype", "bfloat16"],
    ["--sinkhorn-ot-weight", "0.2", "--inject", "kv"],
    ["--sinkhorn-ot-weight", "0.2", "--soft-tokens", "129"],
    ["--sinkhorn-ot-weight", "0.2", "--qa-steps", "0"],
])
def test_icae_sinkhorn_rejects_invalid_configs_before_io(args, capsys, tmp_path):
    output=tmp_path/"not-created.pt"
    with pytest.raises(SystemExit) as e:
        main(["--train","unused","--validation","unused","--gguf","unused",
              "--output",str(output),"--device","cpu","--dtype","float32",*args])
    assert e.value.code==2
    assert "error:" in capsys.readouterr().err
    assert not output.exists()
