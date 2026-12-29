# Serve it

Export a trained run as a standalone model or a LoRA adapter:

```bash
poros export last --format merged
poros export last --format adapter
```

`--format merged` folds the adapter into the base model and writes a standalone folder. `--format adapter` writes the LoRA weights alone for servers that load adapters. To test a run before exporting, run `poros chat <run>`.

A merged export keeps a small adapter (a short run, or a low learning rate): where its change is too small for bf16, `poros export` rounds weights up or down at random, in proportion. Unmerged, a server that runs in bf16 can still lose it, as vLLM with `--enable-lora` does; PEFT keeps it on the NF4 (4-bit) base it trained on, prepared with `prepare_model_for_kbit_training`, so that hidden states are fp32. On a Mac, run it with `poros chat`.

## Ollama

```bash
git clone https://github.com/ggml-org/llama.cpp
python -m venv gguf-venv
gguf-venv/bin/pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
gguf-venv/bin/python llama.cpp/convert_hf_to_gguf.py <merged> --outtype q8_0 --outfile model.gguf
printf 'FROM ./model.gguf\n' > Modelfile
ollama create mymodel -f Modelfile
ollama run mymodel
```

This converts your merged export to a `q8_0` GGUF file in its own venv, creates the `mymodel` Ollama model, and starts it. Replace `<merged>` with the folder `poros export` printed. Passing `<merged>` directly to `FROM` fails in Ollama for Qwen2 models, so convert to GGUF as above.

## llama.cpp

```bash
llama-server -m model.gguf
```

This runs the same `model.gguf` in `llama.cpp` once `llama.cpp` is built or installed (the clone above provides the converter script, not `llama-server`).

## vLLM

```bash
vllm serve <merged>
```

Or serve an adapter on top of its base model:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --enable-lora --lora-modules run=<adapter>
```

Send requests with `"model": "run"` when serving an adapter:

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "run", "messages": [{"role": "user", "content": "Hello"}]}'
```

Install vLLM in its own venv so it does not change the torch Poros uses. vLLM loads LoRA ranks up to 16 by default; for higher ranks, add `--max-lora-rank 32` (or 64, 128, ...). `poros export` prints the command with that flag already set.
