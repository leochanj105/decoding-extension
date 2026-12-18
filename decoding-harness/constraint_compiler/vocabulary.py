"""Token vocabularies for mask generation.

A Vocabulary has the model's vocabulary size (the mask length) and the ids in three groups,
following the special-token policy of src/exhaustive_mask.h (the same as XGrammar's
TokenizerInfo):
    ordinary   (id, decoded bytes): allowed iff the bytes can continue the program
    stop       ids (EOS): allowed iff the program can stop; their bytes are not used
    any other id (decodes to b"", or padding up to the model's vocab_size): always denied
An id is in at most one group; stop wins, so an id that is both EOS and pad (Qwen's
151643) is a stop id. Several ordinary ids may decode to the same bytes.

The Qwen vocabulary is the repository's pinned tokenizer, loaded by the C++ harness's own
loader (src/vocabulary.cc: LoadQwenTokenizer, i.e. XGrammar's TokenizerInfo, which does the
byte-level decoding): load_qwen runs build/dump_tokenizer_info and reads its output, so the
decoded bytes are exactly the harness's, split UTF-8 sequences included.
"""

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent
QWEN_DIR = HARNESS / "data" / "qwen2.5-coder-0.5b-instruct"
DUMP_TOOL = HARNESS / "build" / "dump_tokenizer_info"
FETCH_SCRIPT = HARNESS / "scripts" / "fetch_tokenizer.sh"


@dataclass(frozen=True)
class Vocabulary:
    size: int  # the model's vocabulary size: masks have this many entries
    ordinary: tuple  # (token id, decoded bytes), ascending by id
    stop: tuple = field(default=())  # EOS ids

    def __post_init__(self):
        ids = [i for i, _ in self.ordinary]
        if len(set(ids)) != len(ids) or not all(0 <= i < self.size for i in ids):
            raise ValueError("ordinary token ids must be distinct and in [0, size)")
        if not all(isinstance(b, bytes) and b for _, b in self.ordinary):
            raise ValueError("each ordinary token decodes to non-empty bytes")
        if not all(0 <= i < self.size for i in self.stop) or set(self.stop) & set(ids):
            raise ValueError("stop ids must be in [0, size) and not ordinary")
        object.__setattr__(self, "ordinary", tuple(sorted(self.ordinary)))
        object.__setattr__(self, "stop", tuple(sorted(set(self.stop))))


def parse_dump(text):
    """A Vocabulary from tools/dump_tokenizer_info.cc's output: "vocab_size N", ...,
    "stop_token_ids ...", "special_token_ids ...", then "<id> <decoded bytes in hex>"."""
    lines = text.splitlines()
    header = {line.split(" ", 1)[0]: line.split(" ")[1:] for line in lines[:5]}
    size = int(header["vocab_size"][0])
    stop = tuple(int(i) for i in header["stop_token_ids"])
    special = {int(i) for i in header["special_token_ids"]}
    ordinary = []
    for line in lines[5:]:
        token_id, _, hex_bytes = line.partition(" ")
        token_id = int(token_id)
        if token_id not in special and token_id not in stop:
            ordinary.append((token_id, bytes.fromhex(hex_bytes)))
    return Vocabulary(size, tuple(ordinary), stop)


def load_qwen(directory=QWEN_DIR, tool=DUMP_TOOL):
    out = subprocess.run([str(tool), str(directory)], check=True, capture_output=True)
    return parse_dump(out.stdout.decode("ascii"))


def qwen_identity(script=FETCH_SCRIPT):
    """(repository, revision, {file: sha256}) as pinned by scripts/fetch_tokenizer.sh."""
    text = Path(script).read_text()
    repo = re.search(r"^REPO=(\S+)", text, re.M).group(1)
    revision = re.search(r"^REVISION=(\S+)", text, re.M).group(1)
    return repo, revision, dict(re.findall(r"\[([\w.]+)\]=([0-9a-f]{64})", text))
