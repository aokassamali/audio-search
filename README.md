# Search long audio recordings by question

Search a transcript or ask a question about a recording. The API returns passages with timestamps and speaker labels. If the passages do not support an answer, the system can decline to answer.

[Setup](#setup) · [Run the API](#run-the-api) · [Search results](#search-results) · [Speech act experiments](#speech-act-experiments)

The project also tests whether the sound of a voice helps identify what the speaker is doing. For example, is the speaker asking a question or making an assertion?

**The initial advantage of WavLM disappeared after I grouped recurring speakers across cases.** On the revised test, audio from the correct turn scored about the same as shuffled audio from the same speaker.

## How the system works

1. Dagster processes each recording separately. It converts the audio to 16 kHz mono PCM.
2. Faster Whisper transcribes the recording. Pyannote identifies when each speaker talks.
3. The pipeline combines these results. A language model identifies speaker roles from the transcript.
4. The pipeline splits the text at sentence boundaries and stores a vector for each passage.
5. FastAPI loads the collection at startup. For each query, it ranks passages by keyword matches, vector similarity, or both.
6. The answer service checks that each citation refers to a passage in the search results.

## Setup

Use Python 3.13 and uv. Install `ffmpeg` on your system path. Interactive annotation and speaker review also require `ffplay`.

```bash
git clone https://github.com/aokassamali/audio-search
cd audio-search
uv sync
```

For speaker detection, set `HF_TOKEN` to a Hugging Face token with access to the configured Pyannote model.

In Bash, use this command.

```bash
export HF_TOKEN="your_token"
```

In PowerShell, use this command.

```powershell
$env:HF_TOKEN = "your_token"
```

Speaker roles and `/answer` require an OpenAI-compatible chat server. Check the settings in [audio_search.toml](audio_search.toml).

```toml
[llm]
base_url = "http://127.0.0.1:8080"
model = "local"
timeout_seconds = 120
```

The environment variables `AUDIO_SEARCH_CONFIG`, `AUDIO_SEARCH_SOURCE`, and `AUDIO_SEARCH_CHUNK_VARIANT` override the project settings. Use `LLAMA_CPP_BASE_URL`, `LLAMA_CPP_MODEL`, and `LLAMA_CPP_TIMEOUT_SECONDS` for the chat server.

### Add a recording

The repository does not include the raw recordings. Put your audio file in `data/raw/`. For the example below, use `Sripetch_vs_SEC.mp3`.

The configuration already includes this example. For a new recording, add a section with a unique source key.

```toml
[sources.sripetch]
audio_filename = "Sripetch_vs_SEC.mp3"

[sources.sripetch.speaker_labels]
SPEAKER_01 = "Geiser"
```

The source key (`sripetch`) identifies the Dagster partition. The source ID defaults to the filename without its extension (`Sripetch_vs_SEC`). To change it, set `source_id` in the source section.

Set `default_source_id` and `chunk_variant` under `[app]`.

| Value of `chunk_variant` | Passages to use |
| --- | --- |
| `plain` | Plain transcript |
| `prefer_speaker` | Speaker labels when available, otherwise plain text |
| `require_speaker` | Only passages with speaker information |

### Process the recording

Start the chat server before you run `speaker_roles`. Start Dagster from the project folder.

```bash
uv run dagster dev -f src/dagster_assets.py
```

1. Open [Dagster](http://127.0.0.1:3000).
2. Add a dynamic partition under `audio_files`.
3. Enter the source key from the configuration, such as `sripetch`.
4. Select the assets through `embeddings`.
5. Materialize the partition.

The pipeline requires an explicit choice to run on the CPU. Several partitions can load models into GPU memory at the same time.

## Run the API

After you process at least one recording, start FastAPI in a second terminal.

```bash
uv run uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Check which recordings the server loaded.

```bash
curl http://127.0.0.1:8000/health
```

Use `/search` to retrieve passages. Use `/answer` to ask a question about those passages.

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"query":"How do the petitioner and government disagree about the purpose and limits of disgorgement?","source_keys":["sripetch"],"retrieval_mode":"global","top_k":10}'
```

The response includes the answer and the time range for each citation. This example shows part of the response.

```json
{
  "answerable": true,
  "answer": "Geiser argues that disgorgement must be a remedial remedy that restores funds to the proper owner or injured parties and cannot serve as punishment or deterrence, while the government argues that disgorgement can focus on depriving wrongdoers and deterring misconduct without requiring restoration to investors.",
  "citations": [
    {
      "citation_id": "Sripetch_vs_SEC:1",
      "source_id": "Sripetch_vs_SEC",
      "chunk_id": 1,
      "start": 45,
      "end": 92
    },
    {
      "citation_id": "Sripetch_vs_SEC:80",
      "source_id": "Sripetch_vs_SEC",
      "chunk_id": 80,
      "start": 3420,
      "end": 3463
    }
  ]
}
```


## Search results

### Transcription

The word error rate was **6.448%** against the official transcript after normalization of case, punctuation, and spaces.

| Correct words | Substitutions | Insertions | Deletions |
| ---: | ---: | ---: | ---: |
| 12,020 | 202 | 22 | 603 |

Of 387 groups of deleted words, 88% contained one or two words. About one third of deleted words were adjacent repetitions. The official transcript includes false starts and stage directions. The system also missed substantive words, including a reference to jury trials.

The name `Liu` accounted for 55 substitutions. Other differences came from conventions such as `iii` versus `three`. The score includes these differences. Correcting known aliases would lower the estimated error rate to about 5.8%.

[Word alignment](data/eval/wer_alignment.txt)

### Retrieval

Dense search led both measures on [10 hand-labeled questions](data/eval/queries.json). Recall@5 measures how much reference evidence appears in the first five results. Mean reciprocal rank (MRR) rewards an early first hit.

| Mode | Recall@5 | MRR |
|---|---:|---:|
| BM25 | 0.375 | 0.524 |
| Dense | **0.417** | **0.650** |
| RRF | 0.358 | 0.543 |

BM25 ranks keyword matches. Dense search compares vectors. Reciprocal rank fusion (RRF) combines both rankings. The small sample limits how far these results apply.

### Answers and citations

The [four answer tests](data/eval/rag_eval_results.json) cover direct questions, questions that need several passages, absent topics (`out_of_corpus`), and unsupported premises (`false_premise`).

The prompt asks for a citation for each claim. The response schema limits citation IDs to the passages the system retrieved. This limit depends on the server enforcing the grammar. The final check rejects empty or invalid citations.

A valid citation shows that the passage was available. The tests do not establish that the passage supports every claim.

### Speaker attribution

The system keeps separate evidence for a speaker's identity and role. A nearby name counts only when someone introduces or addresses the speaker. Labels without valid evidence become `unknown`.

The display uses the first available label in this order.

1. Manual correction
2. Identity with high confidence
3. Role with high confidence
4. Raw speaker ID

The output can show `Geiser [SPEAKER_01]`. The stored record retains the original prediction so you can check manual corrections.

- `speaker_overlap_ratio` divides the leading speaker's overlap by all detected speech in the segment. A value near 0.5 can indicate a speaker change.
- `diarization_coverage` divides the duration of detected speech by the segment duration. A dominant speaker can still have low coverage.

Of about 1,650 segments, 82 had an overlap ratio below 0.8. These segments often crossed the boundary between a question and its answer. Search can also return a passage where one speaker describes another speaker's position.

## Speech act experiments

One annotator listened to each turn and labeled its main function, difficulty, and possible alternative interpretation. A turn can serve several functions. A conditional statement followed by a request usually counts as a question. Annotation notes stay out of the model inputs.

### Do measurements of pitch and rhythm help?

Version 2.3 used 80 turns from one Supreme Court argument. The evaluation kept each speaker in one fold.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Text-only, permissive labels | 0.662 | 0.608 |
| Text-only, strict labels | 0.738 | 0.609 |
| Prosody-only, eGeMAPS, 91 features | 0.225 | 0.175 |
| Prosody-only, compact, 8 features | 0.325 | 0.288 |
| Text-only stacker | 0.688 | 0.629 |
| Text plus prosody stacker | 0.613 | 0.522 |
| Majority baseline | 0.475 | — |

Adding prosody to the text model fixed no errors and introduced six. The compact model outperformed the model with 91 features. The language model's confidence varied little across easy and difficult turns.

Strict and permissive labels agreed on 92.5% of turns. Six of eight permissive hypotheticals changed under the strict definition. All disagreements involved difficult turns. Stricter labels increased accuracy mainly by moving examples into common classes.

With permissive labels, real and shuffled prosody both gave 0.6375 accuracy. With strict labels, the scores were 0.750 and 0.7375.

[Experiment summary](data/eval/register_experiment_summary.md)

### Does WavLM capture information about a specific turn?

Version 2.4 kept the first 80 labels and added 320 turns. Each of four Supreme Court arguments contributed 100 turns. The sample included 287 easy turns and 113 difficult turns.

Strict and permissive labels agreed on 97.5% of turns. The strict definition left only four hypotheticals, so the main experiment used permissive labels.

WavLM Base+ produced a 768-value vector for the encoder input and each of 12 transformer layers. The experiment averaged each representation over time and kept WavLM weights fixed. It used four folds and selected the logistic regression penalty within each training fold.

### Why speaker identity changed the result

A justice can have a different speaker ID in each recording. The first split treated those IDs as separate people. Layer 11 scored 0.457 macro F1, with a shuffle test p-value of 0.038.

I ranked potential matches by voice similarity and listened to clips from different cases. The review confirmed 23 matching pairs and merged repeated IDs into eight identities. The [final mapping](data/eval/canonical_speaker_groups_v24.json) contains 28 speaker groups. Each group stays in one fold.

| Representation | Accuracy | Macro F1 |
|---|---:|---:|
| Majority baseline | 0.568 | — |
| MiniLM text embeddings | 0.487 | 0.253 |
| Word and character TF-IDF | 0.588 | 0.300 |
| WavLM best layer with provisional speaker groups | 0.740 | 0.457 |
| WavLM best layer with canonical speaker groups | 0.700 | 0.393 |
| TF-IDF plus WavLM layer 10 | 0.690 | 0.366 |

With the corrected groups, layer 10 scored **0.393 macro F1**. The control shuffled audio vectors among turns from the same speaker. This kept voice identity intact and broke the link between each turn and its audio.

| Comparison | Observed macro F1 | Mean after shuffling | Empirical p-value |
| --- | ---: | ---: | ---: |
| Best of 13 representations | 0.393 | 0.395 | 0.505 |
| Layer 10 alone | 0.393 | 0.360 | 0.079 |
| Text plus audio | 0.366 | 0.349 | 0.158 |

The first comparison repeats layer selection in each of 100 shuffles. It accounts for the chance of finding a high score when testing many layers. The result gives no clear evidence that WavLM identified the function of individual turns.

[WavLM results](data/eval/wavlm_layer_probe_canonical_v24.json) · [Shuffled control](data/eval/wavlm_shuffled_placebo_canonical_v24.json)

### What changed when the model combined text and audio?

Adding audio to TF-IDF raised macro F1 from 0.300 to 0.366. On difficult turns, it rose from 0.203 to 0.312. The model corrected 90 predictions, introduced 49 errors, and changed 18 wrong labels to other wrong labels.

| Label | F1 | Turns |
|---|---:|---:|
| Assertion | 0.766 | 227 |
| Question | 0.696 | 140 |
| Characterization | 0.000 | 20 |
| Hypothetical | 0.000 | 13 |

The [combined model](data/eval/tfidf_wavlm_fusion_canonical_v24.json) recognized the two common classes. Its F1 was zero for both rare classes. The [shuffle test](data/eval/fusion_shuffled_placebo_v24.json) kept the text fixed. It found no clear benefit from pairing each turn with its own audio.

## Limits and implementation notes

- One person labeled all 400 turns. The study cannot measure agreement between annotators.
- The recordings cover formal courtroom speech. The first sample contained no jokes or hyperbole.
- The speaker review focused on the closest matches. It may have missed some recurring speakers.
- The analysis selected and reported the best layer on the same four folds. There was no independent test set.
- Averaging vectors over a turn can hide brief changes in timing.
- The pipeline uses int8 transcription on Pascal GPUs. It converts MP3 files to PCM because seeking in MP3 files gave inconsistent sample lengths.
- NumPy searches the current collection directly. The embedding cache uses passage text as its key. If you change the input field, include the field name in the cache key.

The public evaluation materials use U.S. government audio.
