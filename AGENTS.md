# For an agent (or a person) changing this program

This is the standalone Finetuner: the studio's Finetuner plus corpuses, runs, "Use this one" and Vast rental. It is plain
Node (no packages to install) serving plain HTML pages, and it runs the training as ordinary Python programs. Read this
file, then the file you are about to change. Each file starts with a comment saying what it is for.

## Where things are

| Path | What it is |
| --- | --- |
| `server.mjs` | Starts the web server. Order of routes: Finetuner (`/api/finetune`), app (`/api/app`), `app/library.mjs`, `app/api.mjs`, static files. |
| `app/settings.mjs` | Every path the program uses. Nothing else may name a drive or a folder. |
| `app/http.mjs` | Who may ask: host names, the access key for other machines, other web sites refused. |
| `app/corpora.mjs` | Corpus definitions (`data/corpora/<id>/corpus.json`) and calls to `corpus/catalogue.py`. |
| `app/plans.mjs` | Turns "train this corpus" into steps. **All training settings are listed here.** |
| `app/runs.mjs` | Runs the steps, keeps logs and figures, stop and continue. |
| `app/inuse.mjs` | Which model each corpus carries on from, the scores, "Use this one", going back. |
| `app/vast.mjs` | Vast: key, search, price, rent (typed yes), destroy (typed yes). |
| `app/remote.mjs` | Training on a rented machine: what is sent, the script that runs there, what comes back. A plan's `call` steps (add to the models, save a copy) run on this PC after the result arrives. Each run has its own remote directory. The base model cache is shared. |
| `app/api.mjs` | The routes for all of the above. |
| `app/rentmedia.mjs` | A picture or video model on a rented machine (and FLUX.2 on this PC): collects files and captions, packs `trainers/media/`, passes a Hugging Face token over ssh's input, fetches the LoRA. `web/rentable.js` lists which models; `web/media-lines.js` draws their lines on the Train page. |
| `trainers/media/train.py` | Run on the machine: downloads the model, the trainer at a pinned commit, prepares files, trains. `--plan` prints the commands. Check new flags against the trainer's `--help`. |
| `app/library.mjs` | Browsing this PC, models chosen by path, the tokeniser routes, attaching files to a corpus, media corpus to Finetuner batch, "save a copy to". |
| `app/models.mjs` | What a model on disk is and whether text training can start from it (headers only). Which GGUF kinds can be unpacked. `findModels` searches the model folder, `moreModelFolders`, the Hugging Face, LM Studio and Ollama caches; every model found is listed, with a reason if it cannot be taught. `web/models.js` adds the originals that are in the cloud backup, and `modelRows` there folds every file of a model into the one line the Train page shows. |
| `app/tokenizers.mjs` | The tokeniser library in `tokenizers/` and its download list. Data files only, never code. |
| `app/prep.mjs` | The preparing stage's routes and run plan (PDFs and scans into text). |
| `app/insights.mjs` | "What is in it": serves the figures, starts the measuring, and asks a local model for advice (figures only, never documents; not while the card is busy; suggested settings are saved only by the button). |
| `corpus/insights.py` | The figures for folder and records corpora. A paper set is measured by `corpus/tools/prepare.py insights`, which writes `<corpus>/prepared/insights.json` in the same shape. `catalogue.rebuilding()` keeps the paper list closed while a merge writes a new one. |
| `web/view-insights.js` | The page at `#/insights/<id>`. It adds a tab from `web/versions.js` (`versionsPanel(corpus)`) when that file exists. |
| `corpus/versions.py` | Versions, states and duplicates: works out which document is current, an older version, ended, not yet in force or unknown, and which copies repeat another, by the `versions` block of `corpus.json`. Writes `<corpus>/versions.db`; never changes a document. The comment at the top says how each rule decides. |
| `app/versions.mjs` | The routes for it: the figures, counting a choice without saving it, saving the choice, rules and stated facts (both only in the `versions` block), and the run that reads the corpus again. |
| `web/versions.js` | The "Versions and selection" tab (`versionsPanel`) and the short panel on the corpus page (`versionsSummary`). |
| `app/help.mjs`, `web/help.js` | The Help button: the studio's agent (a read-only chat, session `finetuner-help`), else a local model, else Ollama on the processor when the card is busy. POST from this PC only. |
| `app/optimise.mjs` | "Optimise for this PC": settings from the card, processor and memory; the smaller-batch retry `runs.mjs` uses when the card runs out of memory. `POST /api/optimise`. |
| `app/originals.mjs` | The original behind a packed copy (from the backup lists), its Hugging Face name, and the settings-file-only folder used to plan a run for a model that is not on this PC. |
| `app/unpack.mjs` | "Unpack and teach": picks the folder that gives a packed copy its shape, checks the disk, makes the run. `POST /api/models/unpack`. Output in `data/unpacked/`. |
| `app/gpu.mjs` | The graphics card: directly, or borrowed from the studio when it is running. |
| `lib/finetune/` | The studio's Finetuner, copied unchanged. The Train page uses it for pictures, video and sound. |
| `lib/vast/client.mjs` | The studio's Vast client, copied unchanged (one call at a time, with pauses). |
| `lib/factory/ingest.py` | Reads documents into text (used by both). |
| `corpus/catalogue.py` | Lists a corpus's documents: usable, problems, duplicates, held back; cuts training files. With a version choice saved in `corpus.json` the cut takes exactly what that choice says, and refuses when `versions.db` is out of date. |
| `corpus/waiting.py` | Counts what is new at arXiv, PubMed Central, bioRxiv, medRxiv. Downloads nothing. |
| `corpus/ordinary.jsonl` | Everyday text every new model is also scored on. Made by `make_ordinary.py`. |
| `trainers/dense/train_llm.py` | LoRA fine-tuning of dense models; `--full` trains every language weight and writes a whole model to `<out>/full`. |
| `trainers/dense/make_qa.py`, `app/qa.mjs`, `web/qa.js` | Question and answer pairs (`data/corpora/<id>/qa.jsonl`): written by a model server on this PC or a model folder, approved by the owner, and only then trained on. |
| `web/methods.js` | The four ways of teaching a model and the card memory full training needs. The page, `app/plans.mjs` and `app/remote.mjs` use it. |
| `trainers/qwen4/train_moe.py` | LoRA fine-tuning of Qwen 4 and Qwen 3.5/3.6 MoE (experts rotate through the card; `--experts compact` holds them in 4-bit). |
| `trainers/unpack_gguf.py` | Writes a 16-bit model folder from a packed copy: Qwen 3.5/3.6 and Qwen 4 GGUF (converter changes undone by rule), FP8 folders, other kinds through transformers. `--against <original>` reports the error per tensor. Qwen 4 runs under `python.qwen4`. |
| `trainers/dense/train_search.py` | LoRA fine-tuning of embedding models and re-rankers: question and passage pairs cut from the corpus, score = picking the right passage. The taught model is written to `data/taught/` and added to the models. No "Use this one": pick the taught copy to teach it further. |
| `vendor/py/` | A copy of bitsandbytes for a training Python that does not have it (this PC's Qwen 4 one, which belongs to another project: do not install into it without the owner's yes). Not packed into the portable zip. |
| `vendor/fast/` | The faster maths add-on for Qwen 4 and 3.5 (triton-windows, flash-linear-attention, fla-core, einops; `pip install --target vendor/fast --no-deps`), for the same reason. `moe_common.fast_kernels` puts it on the path, points it at its own C compiler, tests it on the card against a plain version and blocks it if that fails. What it compiles is kept in `data/triton-cache`. `--kernels off` turns it off. Not packed into the portable zip. |
| `trainers/scratch/` | From-scratch training: `tok.py`, `pack.py`, `train.py`, `evalppl.py`. `spread.py` splits one model across cards (PyTorch FSDP2): starting one process per card, building, saving in pieces, writing the finished folder. |
| `web/size.js` | The shape of a from-scratch model for any number of parameters, and the cards it needs. The page and `app/plans.mjs` both use it; the trainer is handed the finished shape (`--shape`). |
| `trainers/eval_loss.py` | The before/after score used by both fine-tuning trainers. |
| `corpus/prep.py` | Reads PDFs and page pictures: text layer or OCR (Surya through llama-server, or Tesseract), cleaning, one JSON per document in `data/corpora/<id>/prepared/`. `catalogue.py` reads that text instead of the file. |
| `corpus/tokens.py` | Shows how a tokeniser cuts text; unpacks the tokeniser inside a GGUF. |
| `web/` | One page, `index.html`. `main.js` picks the view from the address (`#/train`, `#/corpora/<id>`, ...), one `view-*.js` each. `corpus.js` is the corpus card and dialog, `ui.js` the shared pieces, `ui.css` the look. The other `.html` files only forward old links. |
| `data/` | Everything the program makes. Not part of the program. |
| `tokenizers/` | The local tokeniser library. It is excluded from public releases and portable packages. |
| `tests/` | `test_app.mjs`, `test_methods.mjs`, `test_finetune.mjs`, `test_rent.mjs`, `test_library.mjs`, `test_optimise.mjs`, `test_unpack.mjs`, `test_trainers_cpu.py`, `test_prep.py`, `test_versions.py`. All run on the processor only. |

The watcher (in `app/api.mjs`) looks every `watchHours` of a corpus, only while the program runs. It counts and reads;
it never downloads or trains.


## What a run looks like on disk

`data/runs/<id>/run.json` holds the plan (every step's exact command) and the state. It is written before anything
starts. Each step has a log, `<n>-<step>.log`. Figures for the chart are in `metrics.jsonl`. A training run keeps
`data/` (what was trained on, with a `manifest.json` listing the document keys) and `model/` (the adapter or checkpoints).

A trainer talks to the program by printing one JSON object per line: progress
`{"stage": "...", "step": n, "of": m, "loss": x}`, and at the end `{"result": {"ok": true, ...}}` (the from-scratch
programs print `{"program": "...", "ok": true, ...}`). `finished: false` or `stopped: true` means "run me again with
--resume". A file called `STOP` in the output folder means "save and stop".

## How to change common things

* **A training setting**: add it to `FINETUNE_SETTINGS` or `SCRATCH_SETTINGS` in `app/plans.mjs`, pass it to the command
  in the same file, and make sure the trainer accepts it. The form on the page builds itself from the list
  (`basic: true` also shows it to beginners).
* **A new page**: add a `view-<name>.js` in `web/` and one line in `VIEWS` in `web/main.js`.
* **A new kind of corpus**: add it to `KINDS` in `app/corpora.mjs`, teach `scan`/`read_docs` in `corpus/catalogue.py`.
* **A new OCR engine**: add a class with `read(images)` and `close()` to `ENGINES` in `corpus/prep.py`, its name to
  `cleanOptions` and `engines()` in `app/prep.mjs`, and its choice in `web/prep.js`. A run step with `onlyIf: <file>` is
  skipped when the file is not there, so the card is not borrowed for nothing.
* **Versions and duplicates for a corpus**: a `versions` block in its `corpus.json` (the comment at the top of
  `corpus/versions.py` lists what it may hold). Without one, training takes what it always took.
* **A new step** (say, quantising after training): add it to the list in `app/plans.mjs`. `allowFail: true` makes it
  optional. `gpu: true` with `needMiB` makes it wait for the card.
* **A corpus that can fetch by itself**: give its `corpus.json` a `"fetch": {"script": "...", "args": [...]}`. This can
  only be done by editing the file, never from the web page, because it is a program that will be run.

## The web routes

`GET/POST /api/corpora`, `GET/PUT/DELETE /api/corpora/<id>`, `GET /api/corpora/<id>/errors|show`,
`POST /api/corpora/<id>/status|scan|fetch|waiting|exclude|preview|train|adopt|revert`,
`GET /api/runs`, `GET /api/runs/<id>[/metrics]`, `POST /api/runs/<id>/stop|continue|use`, `GET /api/other?id=`,
`GET /api/vast[/machines]`, `POST /api/vast/key|search|quote|rent|addkey|destroy|train` (POSTs from this PC only),
`GET /api/insights/<id>`, `POST /api/insights/<id>/make|advice`, `GET/POST /api/insights/models` (POST from this PC only),
`GET/POST /api/corpora/<id>/prep`, `GET .../prep/doc|page|file`, `POST .../prep/save`,
`POST /api/corpora/<id>/attach|detach|batch`, `GET /api/corpora/<id>/files|thumb`, `GET /api/app/browse`, `POST /api/app/mkdir|save-after`,
`GET /api/models`, `POST /api/models/inspect|add|remove`, `GET /api/tokenizers`, `POST /api/tokenizers/download|add|encode|remove`,
`GET /api/app/ping|check|gpu|settings`, `POST /api/app/settings` (this PC only), `/api/finetune/...` (the studio's),
`GET /api/corpora/<id>/versions`, `GET .../versions/work|asat|diff`, `POST .../versions/count|list`,
`PUT .../versions/select`, `POST .../versions/rules|facts|derive|read|tokens` (whatever writes: this PC only).

## Rules the owner set. Do not weaken them.

* Renting: show the price and get a fresh yes every time. No run rents a machine by itself.
* A rented machine is never destroyed because of an error. It is destroyed only when the owner says so.
* The Vast key lives in one per-user file (the program's own, or else the vastai tool's). Never log it, return it, or put it in the program or a corpus.
* Folders named `licence-needed` stay separate. They are not sent anywhere unless the owner ticks the box for that run,
  and nothing in them is published.
* Documents are never deleted or repaired. A damaged one is left out of training and listed with the reason.
* The model in use changes only when the run finished, scores no worse on held-back and ordinary text, and the owner
  presses "Use this one".
* This PC is shared: processor work runs at below-normal priority; stop only processes this program started, by id;
  never run a card job beside the studio's lease.

## Before you say a change works

```
node tests/test_reliability.mjs
python tests/test_intelligence.py
node tests/test_methods.mjs
node tests/test_app.mjs
node tests/test_finetune.mjs
node tests/test_rent.mjs
node tests/test_library.mjs
node tests/test_optimise.mjs
node tests/test_insights.mjs
python tests/test_compact.py
python tests/test_trainers_cpu.py
python tests/test_versions.py
<the OCR python> -I tests/test_prep.py
```

They use a tiny model on the processor, their own temporary data folder, a pretend Vast and a pretend machine. The
trainers have not been proved by them on a graphics card: a short real run is the only proof of that.
