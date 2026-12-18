import json
import pytest
from calibration_data import TokenizerSession, encode_examples, examples, tokenize_pair
from test_mtp_lossless import DEFAULT_WORKER, make_synthetic_model


def test_buffered_json_lines_do_not_split_unicode_inside_values(tmp_path):
    data=tmp_path/"sample.jsonl"
    row={"prompt":"line1\u0085line2\u2028line3","response":"value"}
    data.write_text(json.dumps(row,ensure_ascii=False)+"\r\n",encoding="utf-8")
    assert examples(data)==[row]
    data.write_text(json.dumps(row)+"\n[]\n",encoding="utf-8")
    with pytest.raises(ValueError,match=":2"):
        examples(data)


def test_actual_native_tokenizer_streaming_preserves_order_and_exact_ids(tmp_path):
    model=tmp_path/"tiny.gguf"
    make_synthetic_model(model)
    # Over 128 KiB in both input and output rather than a one-record micro-case.
    first = [{"prompt":f"Inventory row {i}: number six kept in the east cage. "*15,
              "response":" Model output."} for i in range(180)]
    second = [{"prompt":"Inventory row 183: different source line.", "response":" A."}]
    plain=encode_examples(DEFAULT_WORKER,model,first+second)
    a,b=tokenize_pair(DEFAULT_WORKER,model,first,second,2048,8,streaming=True)
    assert a+b==plain
    assert len(json.dumps(plain))>128*1024
    with TokenizerSession(DEFAULT_WORKER,model) as session:
        assert session.encode(iter(second))==b
    with pytest.raises(ValueError):
        with TokenizerSession(DEFAULT_WORKER,tmp_path/"missing.gguf") as session:
            session.encode(first[:1])
