"""Qwen 4's own tokenizer and chat encoding (tokenization_qwen4.py and encoding_qwen4.py IN THE MODEL FOLDER), behind the small
tokenizer interface that train_llm.py's data functions use.

Why a wrapper: Qwen 4 encodes a conversation segment by segment (only the protocol markers may become control tokens; everything a person
wrote stays ordinary text), so token ids must NOT come from tokenizing a rendered string. render_messages() asks encode_reply() for the ids.
Documents are encoded as ordinary text too. Code is loaded from the local folder only, never from the network.
"""
import hashlib
import importlib
import os
import shutil
import sys
import types

CODE_FILES = ("tokenization_qwen4.py", "encoding_qwen4.py")


class Qwen4Data:
    chat_template = "Qwen 4 encoding (encoding_qwen4.py)"  # truthy: the rows are not counted as "no template"

    def __init__(self, tok, encoder):
        self.tok = tok
        self.encoder = encoder

    # ---- what render_text / render_messages / check_rendering / the trainer use
    def __call__(self, text, add_special_tokens=False):
        """a document (or any data): a control-token string inside it stays ordinary text"""
        return {"input_ids": self.tok.tokenize_segment(text, allow_special=False)}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        """the rendered STRING (for the end marker and the checks; never tokenized for training)"""
        return self.encoder.render_string(msgs, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking)

    def encode_reply(self, msgs):
        """(prompt ids, reply ids) of a conversation whose last message is the assistant's, thinking off. The reply is what the model's
        own training encoding marks trainable in the last turn (the answer and its end marker); everything before it is the prompt."""
        segs = self.encoder.encode(msgs, add_generation_prompt=False, enable_thinking=False)
        start = max(i for i, s in enumerate(segs) if s.tag == "asst/role" and s.text.startswith("<|im_start|>"))
        ids, lab = self.encoder.to_tokens_and_labels(segs[start:])
        marked = [i for i, x in enumerate(lab) if x != -100]
        first, last = marked[0], marked[-1]
        if len(marked) != last - first + 1:
            raise ValueError("the trainable part of the last reply is not one run")
        return self.encoder.to_tokens(segs[:start]) + ids[:first], ids[first:last + 1]

    def decode(self, ids):
        return self.tok.decode(list(ids))

    @property
    def eos_token(self):
        return self.tok.eos_token

    @property
    def eos_token_id(self):
        return self.tok.eos_token_id

    @property
    def pad_token(self):
        return self.tok.pad_token

    @pad_token.setter
    def pad_token(self, value):
        self.tok.pad_token = value

    @property
    def pad_token_id(self):
        return self.tok.pad_token_id

    def save_pretrained(self, path):
        saved = self.tok.save_pretrained(path)
        folder = os.path.dirname(sys.modules[type(self.tok).__module__].__file__)
        for name in CODE_FILES:  # the saved tokenizer is not usable without its code
            shutil.copyfile(os.path.join(folder, name), os.path.join(path, name))
        return saved


def folder_module(base, name):
    """a module of the model folder, imported from that folder's own .py files (they import each other relatively, so the folder is
    given to Python as a package). Not AutoTokenizer(trust_remote_code=True): that refuses to load without the xgrammar package, which
    only a grammar method of the tokenizer (never used here) needs. No bytecode is written into the model folder."""
    path = os.path.abspath(base)
    package = "qwen4_folder_" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]
    if package not in sys.modules:
        parent = types.ModuleType(package)
        parent.__path__ = [path]
        sys.modules[package] = parent
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        return importlib.import_module(f"{package}.{name}")
    finally:
        sys.dont_write_bytecode = keep


def load(base):
    module = folder_module(base, "tokenization_qwen4")
    tok = module.Qwen4Tokenizer.from_pretrained(base, local_files_only=True)
    return Qwen4Data(tok, module.Qwen4ChatEncoder(tok))
