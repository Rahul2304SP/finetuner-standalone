# Finetuner Standalone

Created by [Rahul Parmeshwar](https://github.com/Rahul2304SP) · [Apache 2.0](LICENSE) · [Cite the project](CITATION.cff) · [Contribute](CONTRIBUTING.md)

One program that trains models from your files and your corpuses, on this PC or on a rented one, with a web page to
watch it.

## First install

Install Node.js 20.19 or newer and Python 3.11 or newer. Run `setup.cmd` on Windows or `sh setup.sh` on Linux to set up the training environment. For a UI-only preview use `node server.mjs`. No account or rented GPU is needed to explore the app.

Bring your own documents, models and local settings. Setup generates a small general-language evaluation fixture from the source in `corpus/make_ordinary.py`.

## A first experiment

1. Create a folder corpus, attach documents and scan. Use **Inspect dataset** to examine repetition, possible OCR damage, quality scores, token lengths and source distribution. A local embedding encoder enables approximate semantic matches. A local tokenizer replaces the four-character estimate.
2. Select a model and open **Expert**. Filter by quality, omit similar texts or balance the limited sample by source or paper field. Run an audit after rescanning. No originals are edited.
3. For a dense language model or supported Qwen MoE, try three short trials by setting the updates per trial. The trainer varies learning rate, batch and, for new adapters, rank. It measures development loss on a training-only slice. Trials consume time and GPU memory. The resource calculator accepts seconds per update and an hourly rate.
4. Optionally use curriculum order, score validation loss periodically and set early-stop patience. The best validation weights are saved separately in `model/best`. **Use this one** evaluates the final model and still requires your approval.
5. Review the run report, ancestry, dataset fingerprint, validation loss and ordinary loss. For dense models, **Compare answers** runs the starting and finished models locally, one after the other. Create repeatable tests with expected and forbidden phrases. These catch specific mistakes and require human review for broader factual accuracy.
6. For response distillation, open a corpus’s **Questions and answers**, pick a local teacher and supply prompts. Review the generated replies before training a smaller student with the approved pairs. Keep test prompts separate. The app stores source assignments so related answers stay on one side of the split. Earlier training cannot be undone.
7. For GGUF export, configure the llama.cpp conversion directory and quantiser. Local dense adapters are merged on CPU into a separate copy. Q4_K_M, Q5_K_M and Q8_0 preserve the original weights. Allow room for intermediate models. Remote adapter export is disabled.

Open **Checkpoints and exports** on a finished or interrupted training run to inspect file sizes and save a separate copy in the folder configured under **This PC**. Check interrupted files before using them.

The Runs page shows free disk space, queue controls, health readings from the first NVIDIA GPU, recent outcomes and estimated costs based on local rental records. Keep the server running for scheduled jobs. New rentals use separate job folders. A failed verification retries the download on Continue. Older jobs in shared remote folders require manual recovery.

## Start it

Double-click `start.cmd` (Linux: `./start.sh`). The page opens at http://127.0.0.1:8770/.

The switch at the bottom left chooses **Beginner** (one step at a time, safe choices) or **Expert** (everything on one
page: all settings, presets, the exact commands, logs and comparing runs).

* **Train**: pick a model, pick a corpus, say how much to learn and where to save it, check, start. Text models learn
  from documents; picture, video and sound models learn from a media corpus, with captions.
* **Corpora**: one card for each set of material, with its own colour and sign. Open one to see what is in it, add
  documents, look at what was left out, and go back to an earlier model. A watcher looks for new material.
* **Runs**: progress and the loss chart, stop and continue, "Use this one".
* **Library**: the models on this PC (browse to add one from anywhere, including a `.gguf` file) and the tokenisers,
  with a box to see how each one cuts up your own text.
* **Rented GPU**: Vast.ai, with your key. Every rental shows its price and waits for you to type it.
* **This PC**: what is ready and what is missing, where the tools are, and the default save folder.

Every file is trained through a corpus. To add your own: **New corpus**, then **Attach files** (or point it at a folder).

## Four ways to teach a model you have

Chosen on the Train page, or as each corpus's default in its settings. From-scratch training and search models are not
affected.

* **LoRA add-on** (as before). The model's weights stay frozen and a small add-on learns your documents.
* **Full fine-tuning.** Every language weight is trained on your documents and your approved questions and answers, in
  bf16 with AdamW and gradient clipping, saving as it goes so that a stopped run carries on. The result is a whole new
  copy of the model. It needs about 8 bytes of card memory a parameter (6 with the 8-bit optimiser): about 3.7 billion
  parameters on a 32 GB card. A model that will not fit is refused before anything starts, or goes to a rented card.
* **Continued pretraining.** The same, on your raw documents only, with held-back documents never trained on.
* **Questions and answers.** An add-on trained only on pairs you have approved, on top of the base model or of a fully
  trained one. Pairs your corpus already holds come in approved; otherwise a chat model on this PC (the studio's, LM
  Studio, Ollama, or a model folder) writes some from your documents, and they wait on the corpus page for you to
  approve, change or reject. Training starts once 8 are approved.

The full ways are not offered for GGUF files or for the big mixture-of-experts models (Qwen 4, Qwen 3.5 and 3.6 MoE).
Through the web API the four are `method`: `lora`, `fft`, `dapt`, `sft` (`finetune` still means `lora`).

## Optimise for this PC

On the Train page's settings step, **Optimise for this PC** reads the graphics card, processor and memory and sets the
batch size and related settings so training runs as fast as the PC allows. It keeps each update the same size, so what
is learned does not change. The figures are worked out, not timed; if the card runs out of memory during a run, the run
halves the batch and carries on. Press it again after moving the program to another PC.

## Models that are bigger than your card

* **This PC, made faster.** For mixture-of-experts models (Qwen 4, Qwen 3.5/3.6 35B) the frozen expert layers are held
  on the card in 4-bit, so most are never copied. Timed on 28-Dec-2026 with Qwen 4 35B on an RTX 5090, 8 passages of
  about 1,500 tokens: 5.1 seconds a step against 14.9 for full 16-bit, 22 layers kept on the card against 7, and the
  loss over the first 5 steps within 0.03. Loading takes about 2 minutes longer, which pays for itself after about a
  dozen steps. A full run was compared too (29-Dec-2026, 200 papers, 326 steps): the scores matched the 16-bit way within the measuring error, and training took about 1.5 hours against about 6. "Exact" under Expert settings switches it off.
* **Faster maths for Qwen** (29-Dec-2026). A small add-on (flash-linear-attention, with triton-windows on Windows) takes
  a Qwen 4 training step on an RTX 5090 from 16.6 to 12.1 seconds, loss figures within 0.006 on 9 steps. The trainer
  tests it on your card first and goes without it if the test fails. The first run on a computer takes a few minutes
  longer while it builds its card programs. It comes with `pip install -r requirements-train.txt` on Windows; on Linux
  install flash-linear-attention by hand (not tried there). "Off" under Expert settings switches it off.
* **A rented GPU**, for writing and search models alike. The price is shown and typed back before anything is rented. The
  machine downloads the model from Hugging Face, so a changed copy on this PC (merged, abliterated) is not what it
  trains: the program says so and offers the model it was made from. The machine bills until you press Destroy.

The Vast key you save in the program is used first; without one, the key in `~/.config/vastai/vast_api_key` is used.

## A model built from nothing, at any size

On the Train page choose **Build a new model from scratch**. Besides the five small sizes there is **Any**: type the number
of parameters (500M, 7B, 1T, up to 100T). From 20 billion up it is a mixture of experts unless you say otherwise; the
width, layers and experts are worked out, and Expert mode lets you set them yourself. The page says what the size needs.

* **This PC** trains what its card holds (on a 32 GB card, a few billion parameters).
* **A rented GPU** takes a single machine of up to 8 cards. The model is split across them.
* **Your own cluster** is for anything bigger. The data is cut and the tokeniser built on this PC, and the run's folder gets
  a `launch.sh`. Put the program and that folder where all the machines can read them and run the script on each.

A model split across cards saves in pieces and carries on from them; the finished weights are written as an ordinary
model folder. Splitting has been tried on this PC's processor with two processes and a tiny model, never on several real
cards, and a very large one has never been trained.

## The model list

On the Train page each model is one line, however many files of it you have, with the same two buttons: **This PC** and
**Rented GPU**. "N more" opens the other files of that model (its packed copies, changed copies, the copy in your cloud
backup). Search and re-ranking models are under **Search**.

Every 16-bit original in the cloud backup is on the list. **This PC** says how big it is and how much disk will be left,
then brings it back; **Rented GPU** needs no download here. The exceptions are said on the line: a 4-bit copy cannot be
taught, a few mixture-of-experts models are too big for one home card even in 4-bit, and a model that needs its maker's
own program code is not built yet. Video models in the backup are brought back from their tiles in the same way; they
cannot be rented yet.

## Picture and video models on a rented card

On the Train page, Pictures and Video show one line a model with **This PC** and **Rented GPU**. Renting is set up for
FLUX.2 dev, Wan 2.1 and Wan 2.2 image-to-video, and LTX-2.5. Your files and captions are sent, the machine downloads the
model and its trainer (musubi-tuner, or Lightricks' own for LTX), and the LoRA comes back into your LoRA folder.

FLUX.2 and LTX-2.5 are downloaded by a signed-in Hugging Face account only: accept the terms on their pages once, and
paste a token when asked. It is passed to the machine for the download, deleted there, and never written on this PC.

FLUX.2 can also train on this PC once it has been brought back from the backup (113 GB). The Fun, VACE, speech and
animate versions of Wan need more than captions (a control video, camera path or sound track for every clip), so they
are not offered.

None of this has run on a real rented card yet, and FLUX.2 has not run on this PC yet.

## Models that looked unusable

* **Packed copies** (the newer Qwen GGUF files, Ollama's Qwen copies, FP8 folders): **Unpack and teach** writes a 16-bit
  folder with the copy's own weights and changes, then teaches it. It needs disk space, shown on the button. What the
  packing lost stays lost.
* **Search and re-ranking models** are taught to find the right passage for a question, using pairs cut from your
  corpus. The score is how often the right passage comes first, before and after. The taught copy appears in your models.
* **Where this copy cannot be taught** (Ollama's other copies, some community models), **Rented GPU** still works.
* Page-reading, picture and number-forecasting models need other kinds of material. Teaching them is not built.

## What is in a corpus

Open a corpus and press **What is in it**. It shows how much text there is, where it comes from, when it was written, the
licences, what is good and what is flawed in a sample of the text, and how much of it your card gets through in a night,
a week and a month. For a research paper set you can also look at the machine learning papers alone and make a second
corpus of just those.

**Ask a model about it** sends those figures, never your documents, to a model on this PC (the studio's chat, LM Studio
or Ollama) or to an address you give. It is not asked while the graphics card is busy. Everything else on the page works
without a model.

## Help

The **Help** button (bottom of the side bar) answers questions about the program and about the page you are on. With the
studio running and the card free, the studio's agent answers, loading its model if needed, in a read-only chat kept
apart from your own. While the card is busy a small Ollama model answers on the processor, if you have Ollama.

## A corpus that moved, or another PC

The documents are not inside this folder. Open the corpus, then **Settings**, and point **Folder with the documents** at
where they are now. A research paper set keeps working when the whole folder is moved or copied.

## PDFs and scans

Open the corpus and press **Prepare**. Each page with sound text in the file is read directly. Scanned pages and
pictures of pages are read by OCR: **Surya** (best, needs the graphics card: on a processor one page had not finished after 25 minutes) or
**Tesseract** (rougher, processor only). Repeated headers, footers and page numbers come off, and words split at line
ends are mended. A page that cannot be read properly is left out and listed, never guessed. Click a document to see the
page beside the words read from it. The result is a **train-ready file** (`train-ready.jsonl`, one document per line)
that you can download or save wherever you like, and the corpus trains from the same text.

Closing the window stops the program and any training it started. A stopped run carries on from its last save with
"Continue".

## Watch it from another device

On **This PC**, set "Address the page listens on" to `0.0.0.0` and give an access key of at least 8 characters, then
start the program again. Other devices on your network open `http://<this PC's address>:8770/` and type the key. Renting,
destroying and the Vast key still work only on this PC. The page is plain http: do not put it on the open internet.

## Put it on another PC

1. Run `pack.cmd` here. It makes `finetuner-portable.zip` without your data or this PC's paths.
2. Copy the zip to the other PC and unpack it.
3. Install Node.js 20 or newer and Python 3.11 or newer there.
4. Run `setup.cmd` (Linux: `./setup.sh`). It makes a Python environment in the program folder and downloads PyTorch and
   the other libraries (about 3 to 4 GB).
5. Run `start.cmd`, open **This PC** to see what is missing, then make your corpora with **New corpus**.
6. For OCR of scans, also get llama.cpp (the `llama-server` program) and the two Surya 2.5 GGUF files
   (`surya-2.5.gguf` and `surya-2.5-mmproj.gguf`, about 1.4 GB, from datalab-to on Hugging Face), and set both under
   **This PC, Page reading**. PDFs that already hold their text need neither.

Models are not in the zip; put them in `models\llm` or point **This PC** at the folder they are in. The Train page also
finds models in the download caches (Hugging Face, LM Studio) and in any folder you name under **Other folders with text models**. Qwen 4 needs a very
new transformers library; `setup.cmd` installs the newest one. llama.cpp is only needed to make GGUF files.

To bring a trained model along, copy its adapter folder, open the corpus, press **Earlier models**, then **Put an adapter you already have into use**.

## Where your things are

Everything the program makes is in `data\`: corpus lists, attached files, runs, logs, trained models. Copies of finished
models go to `saved\` or to the folder you choose. Your documents stay where they are
and are only read. To change what another agent should know about the program, see `AGENTS.md`.
