# binary-mlc-llm-libs

Model libraries are stored in the format:

```
{model_name}/{model_name}-{quantization}-{metadata}-{platform}.{suffix}
```

Metadata: 
- `ctx`: context window size
- `sw`: sliding window size
- `cs`: prefill chunk size

For default configurations of metadata, we do not include that in the file name. We also do not include prefill chunk size if it is the same as the context window size or sliding window size (the default choice).

### Default Metadata

<table style="width:100%">
  <thead>
    <tr>
      <th style="width:25%"> </th>
      <th style="width:20%">Context Window Size</th>
      <th style="width:20%">Sliding Window Size</th>
      <th style="width:20%">Prefill Chunk Size</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Llama-3-8b-Instruct</td>
      <td>8192</td>
      <td>N/A</td>
      <td>1024</td>
    </tr>
    <tr>
      <td>Llama-3-70b-Instruct</td>
      <td>8192</td>
      <td>N/A</td>
      <td>1024</td>
    </tr>
    <tr>
      <td>Llama-2-7b-chat-hf</td>
      <td>4096</td>
      <td>N/A</td>
      <td>4096</td>
    </tr>
    <tr>
      <td>Llama-2-13b-chat-hf</td>
      <td>4096</td>
      <td>N/A</td>
      <td>4096</td>
    </tr>
    <tr>
      <td>Llama-2-70b-chat-hf</td>
      <td>4096</td>
      <td>N/A</td>
      <td>4096</td>
    </tr>
    <tr>
      <td>Mistral-7B-Instruct-v0.2</td>
      <td>N/A</td>
      <td>4096</td>
      <td>4096</td>
    </tr>
    <tr>
      <td>RedPajama-INCITE-Chat-3B-v1</td>
      <td>2048</td>
      <td>N/A</td>
      <td>2048</td>
    </tr>
    <tr>
      <td>phi-2</td>
      <td>2048</td>
      <td>N/A</td>
      <td>2048</td>
    </tr>
    <tr>
      <td>phi-1_5</td>
      <td>2048</td>
      <td>N/A</td>
      <td>2048</td>
    </tr>
    <tr>
      <td>gpt2</td>
      <td>1024</td>
      <td>N/A</td>
      <td>1024</td>
    </tr>
    <tr>
      <td>gpt2-medium</td>
      <td>1024</td>
      <td>N/A</td>
      <td>1024</td>
    </tr>
  </tbody>
</table>

## WebLLM model libraries

The WebAssembly model libraries under `web-llm-models/` are distributed under
the [Apache License 2.0](LICENSE). If you bundle a library with your app,
include [LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) in the distribution.
If you modify a library, mark the changes as described in Section 4 of the license.

Model weights, tokenizers and configuration files are distributed separately.
Check the model repository for their license and attribution requirements.

### Build sources

The WebAssembly libraries include the TVM runtime and TVM FFI. The
`v0_2_87` build also includes TVM TIRx. The table lists the source revisions
for the original builds. Later additions to a directory may use different revisions.

| Libraries | MLC LLM | TVM |
| --- | --- | --- |
| [v0_2_84](https://github.com/mlc-ai/binary-mlc-llm-libs/pull/165) | [2008fe8](https://github.com/mlc-ai/mlc-llm/commit/2008fe8343e1f40ef89ee57b9287aebcf1b86c98) | [bc1a904](https://github.com/apache/tvm/commit/bc1a904ec1ad89454ee6577d66cde1268b8f6bc8) |
| [v0_2_86](web-llm-models/v0_2_86/build-manifest.json) | [42fa855](https://github.com/akaashrp/mlc-llm/commit/42fa855891fcb5825bf0911047d7c91e8234abd1) | [be03dc9](https://github.com/akaashrp/tvm/commit/be03dc94b001269b88ae010d2ac352256be55579) |
| [v0_2_87](https://github.com/mlc-ai/binary-mlc-llm-libs/pull/168) | [44fd06d](https://github.com/mlc-ai/mlc-llm/commit/44fd06d04f22c87820e205b0f2b2e5e6a1f6ca85) | [e345029](https://github.com/apache/tvm/commit/e345029cedf0be76a087fcad9c89a97bed4f7204) |
