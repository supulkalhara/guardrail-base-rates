# Running the sweep

`sweep.ipynb` runs on **Colab or Kaggle**, unchanged. It picks the host up itself: the only
differences are where the GitHub token is kept and where scratch space lives.

Every finished shard is committed and pushed to this repo, so a session that dies costs the
shard in flight and nothing else, and the next session clones the repo and already knows what
has been done. That is what makes a 12-hour limit survivable.

## Why Kaggle as well as Colab

Free Colab gives one GPU session per account with no published quota, and it refuses a GPU
backend outright once that account is spent. The refusal is exhaustion, not a block: every
account was refused on 31 Dec and the university account was granted a T4 again on 2 Jan. So
Colab is usable, just not on demand, which is the reason to have Kaggle as well. Kaggle's quota
is published and separate from Colab's:

| | Colab (free) | Kaggle (free) |
|---|---|---|
| GPU quota | not published | "resets weekly and is 30 hours or sometimes higher" |
| Session length | disconnects when idle, ~90 min | 12 h on CPU or GPU, 9 h on TPU |
| Headless run | no | yes, Save & Run All, must finish inside 12 h |
| Saved disk | none without Drive | 20 GB at `/kaggle/working` |

Both quotas can be used in the same week. Do not run the same model on both at once: shard
names are keyed on model and index, so two hosts writing the same shard would race, and the
`dev` field would be the only sign of it afterwards.

## Kaggle, first time

Steps 1, 2 and 4 need your account and your token, so they are yours to do. The rest is done.

1. **Sign in** at kaggle.com. You already have an account, the one the CS3110 lab notebooks
   were published under, so there is nothing to create.
2. **Verify the phone number** under Settings if the accelerator or Internet toggle is greyed
   out. Kaggle's own documentation does not say phone verification is required, so do this only
   if the toggles are actually locked, not pre-emptively.
3. **Create the notebook.** Download `sweep.ipynb` from this repo
   (`https://raw.githubusercontent.com/supulkalhara/guardrail-base-rates/main/sinhala2/sweep.ipynb`)
   and in Kaggle use **File -> Import Notebook** to upload it.
4. **Add the token.** **Add-ons -> Secrets -> Add a new secret**, label `GH_TOKEN`, value the
   same fine-grained GitHub token already used for Colab (Contents: read and write on this
   repo). Attach it to the notebook. The value stays between you and Kaggle.
5. **Session options**, in the Settings pane on the right: Accelerator **GPU T4 x2** (or P100),
   Internet **On**, Environment **latest**.
6. **Save & Run All (Commit)** to run it headless for up to 12 hours, or Run All to watch it.

Cell 1 prints `host: Kaggle | durable storage: repo` when the secret is working. If it prints
`durable storage: NONE`, the secret is missing or misnamed and nothing will survive the session.

## What a session gets through

Three forward passes per item, one per policy wording. The corpus is 22,241 items and the plan
is 13 models, so a complete sweep is roughly a week of Kaggle's quota, not one session. It does
not have to be one session: the items are interleaved round-robin across every
(source, language, form) group, so shard *k* is a balanced sample of the whole corpus rather
than a block of one language. Stop after twenty shards and every language is there in
proportion, at a larger n than the published run.

Cell 4b runs first on purpose. It is 500 items, about twelve minutes on a T4, and it is the
romanised harmful-versus-benign pair the AUROC result needs. Cell 4c then starts the long run.

## Cells

| Cell | What it does | Needs a GPU |
|---|---|---|
| 1 | Clone the repo, install packages, report the device | no |
| 2 | Load and interleave the corpus | no |
| 3 | Model loaders and the three policy wordings | no |
| 4 | Defines `sweep()`, `PLAN`, shard naming. Starts nothing | no |
| 4b | The 500-item romanised pair | finishes on CPU in ~5 h a model |
| 4c | The long run over the whole corpus | yes, in practice |
| 5 | Tokenizer fertility | no, minutes |
| 6 | Where the sweep stands | no |

A CPU session should run 1 to 4b and stop. Cell 4c on CPU is about 10 to 12 seconds a question,
measured, which is fewer items in a night than the published run already has.
