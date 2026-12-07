# Margin writing editor

Paste a mathematical passage of up to 4,000 characters into Margin to review the
editor's proposed wording. Accept, dismiss or undo individual edits, then copy the
reviewed passage. The editor defaults to local inference. You can also send a
passage to a cloud model. In both modes, Margin checks formulas, citations and
selected changes of claim before showing an edit. Readers make the final
decision about mathematical meaning.

## Start Margin

Use Python 3.11 or newer. From the repository root, run the following command.

```bash
PYTHONPATH=src python3 -m mathwriting_rl.polish_app
```

Open **Review** and choose **Try a worked example** for an offline demonstration.
Use `--port` to change the local port or press Ctrl+C in the terminal to stop
the app. After package installation, `math-writing-polish` starts the same app.
[Open the review page](http://127.0.0.1:8765/review)

## Polish with the local OLMo adapter

Local inference requires `llama-server` (tested with llama.cpp build b12776)
and two GGUF files. The tested base is the Q8_0 conversion
of **allenai/OLMo-2-1124-7B-Instruct** at revision
`470b1fba1ae01581f270116362ee4aa1b97f4c84`. The tested editor uses
`tcs-sft-broad-v1.f32.gguf`, a LoRA adapter trained on 1,954 theoretical CS
revision pairs. Obtain the trained adapter separately from the project maintainer,
or supply your own compatible OLMo editing adapter converted to GGUF.
[Base checkpoint](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/tree/470b1fba1ae01581f270116362ee4aa1b97f4c84) ·
[llama.cpp runtime](https://github.com/ggml-org/llama.cpp)

From the repository root, set the paths for your installation and start Margin with those settings.

```bash
export POLISH_LLAMA_SERVER=/path/to/llama-server
export POLISH_BASE_GGUF=/path/to/OLMo-2-1124-7B-Instruct.Q8_0.gguf
export POLISH_ADAPTER_GGUF=/path/to/tcs-sft-broad-v1.f32.gguf
PYTHONPATH=src python3 -m mathwriting_rl.polish_app
```

Choose **Try an example**, then **Suggest edits**. The first request loads the
model. [Open Margin](http://127.0.0.1:8765/)

## Polish with a cloud model

For cloud-only use, start Margin and choose **Cloud model** on the **Polish**
page. You can skip the GGUF downloads and local model setup.

- **Provider API or RunPod.** Type the model ID supplied by your provider,
  enter its base URL and API key, and click **Use API model**. For a self-hosted
  fine-tune, use the ID under which your inference server serves the editor
  and its adapter. [Open the model ID field](http://127.0.0.1:8765/?model=cloud#cloud-model-id)
- **ChatGPT plan.** Install the sign-in dependency with
  `python -m pip install -e '.[review]'` and connect an eligible ChatGPT
  account. On **Polish**, choose one of the model IDs available to that account
  and click **Use ChatGPT model**.

Check the displayed provider and model, then click **Suggest edits**.
This sends the passage to that model. The browser shows
individual changes for you to accept or dismiss. Polish and Review share the
provider connection, and choosing **Local editor** uses the local LoRA.

## Review an argument

Choose **Upload a whole paper** at the top of **Review** to import a text-based
PDF, UTF-8 LaTeX, Markdown, or plain-text manuscript. Margin extracts the text
locally and shows a preview with the number of sections. Files can be up to
20 MiB with up to 500,000 extracted characters. PDF extraction uses Poppler’s
`pdftotext`. For a scanned paper, run OCR first or use the text source. For a
multi-file LaTeX project, upload the compiled PDF or a combined source file.
[Open whole-paper review](http://127.0.0.1:8765/review#paper-upload)

Check the extracted text, especially formulas and multi-column PDFs. Selecting
a file keeps it on this computer. Starting the review sends the extracted
sections to the selected model one at a time, with short excerpts from the
opening and nearby sections for context. Each call can use plan allowance or
API credits. Notes link back to the quoted text within their source section,
identified by PDF page range or source line range. The progress display shows
which sections have been reviewed. You can pause between sections or resume
after a failed request while the page stays open.

Open **Review** in Margin and choose **Try a worked example**. The example
examines a greedy matching argument on four vertices. Each note quotes the
passage, explains one issue and gives the author a concrete check or a shorter
proof. **Locate in excerpt** selects the corresponding text. The worked example
runs offline and includes a source for the matching theorem.

Open the [review page](http://127.0.0.1:8765/review) and choose a model connection.

- **ChatGPT plan.** Install the sign-in dependencies with
  `python -m pip install -e '.[review]'`. Select **Continue with ChatGPT**,
  choose your account on OpenAI’s sign-in page, and allow Margin to use your
  plan. Return to Margin to see the models available to that account. Plan
  mode uses the public Responses API with your granted ChatGPT allowance or
  available ChatGPT credits. Access depends on your plan and workspace.
  [OpenAI’s guide for locally hosted apps](https://developers.openai.com/siwc/token-sharing-open-source)
- **API key.** Enter the **Model ID** and base URL supplied by a compatible
  Chat Completions provider. A hosted endpoint requires HTTPS and a key. For
  a local model, use its loopback URL (for example, `http://127.0.0.1:8000/v1`)
  and its served model ID. The endpoint must support JSON object responses.

Paste a passage and its assumptions. You can also add the bibliography and
literature search terms.
**Run review** sends the excerpt and supplied references to the displayed model.
Only the search terms go to Crossref. A blank search skips literature lookup.

Active ChatGPT credentials and API keys stay in the local server's memory.
Margin retains its installation ID and account registration identifiers for
returning sign-ins. After a server restart, use **Continue with ChatGPT**
again. **Disconnect** signs the account out of Margin. You can also manage
plan usage and permissions in [ChatGPT settings](https://chatgpt.com/settings/usage).
To supply API-key defaults at startup, set `MARGIN_REVIEW_MODEL`,
`MARGIN_REVIEW_BASE_URL` and, for a hosted provider, `MARGIN_REVIEW_API_KEY`.

The reviewer can flag a proposed counterexample, a step requiring an additional
assumption, a possible citation or a simpler argument. Each returned note must
match a unique quotation from the passage. Literature suggestions draw from up
to five DOI-linked records. The author can follow the link to check the theorem,
its hypotheses and whether the manuscript already cites it. The reviewer’s accuracy and
usefulness on real papers still need reader evaluation. For the trained editor’s
results, see the [Qwen editing experiment](qwen36-tcs.md).
