# A small GPT that learns to write, character by character

A transformer in the style of GPT, trained to predict the next character of a text. It is
an example for the `autodiff` package of [Suravi](https://github.com/dibyendumajumdar/Suravi),
which gives Lua Torch tensors with `backward()`, modules and optimizers in the shape of
PyTorch. It runs on Lua 5.5 and on Ravi, on a CPU.

| File | |
|---|---|
| `gpt.lua` | The model: self-attention with several heads, the feed-forward part, the block, the GPT, and `generate`. About 200 lines with comments; this is the file to read. |
| `text.lua` | Reads a text, numbers its characters, cuts random batches. Also makes the made-up text that is used when no file is given. |
| `train.lua` | Trains a model and prints a sample. |
| `sample.lua` | Writes text with a saved model. |

Run `lua test.lua` from this folder to check batch windows and sampling temperatures.

## Running it

From this folder:

```
lua train.lua
```

Without a text file it learns a made-up text of simple sentences ("The cat sees the river
at night."). The loss starts at the value of a random guess and falls quickly:

```
74542 characters of text, 31 different ones
104128 parameters
before training: training loss 3.4362, validation loss 3.4336 (a guess at random gives 3.4340)
step 100: training loss 1.5736, validation loss 1.6011, 30 ms a step
step 200: training loss 0.7192, validation loss 0.7161, 31 ms a step
step 300: training loss 0.5159, validation loss 0.5228, 31 ms a step
final validation loss: 0.5286
```

After 300 steps the sample is mostly words with mistakes. With `-iters 1500` (under a
minute) it writes correct sentences:

```
A small bird calls the river and the teacher calls a red house again. A small bird likes
the river at night.
```

Each of the training and validation splits needs at least `blockSize + 1` bytes
for the input and its shifted target. Choose a smaller `-blockSize` for short
texts. Sampling requires a finite `-temperature` greater than zero (default 1).

To learn from a real text, give a file. Any plain text of a few hundred kilobytes or more
will do, for example the collected plays of Shakespeare from Project Gutenberg:

```
lua train.lua -data input.txt -nLayer 4 -nHead 4 -nEmbd 128 -blockSize 64 -batchSize 32 -iters 5000 -lr 0.001 -dropout 0.1 -save model.t7
lua sample.lua model.t7 -n 500 -start "KING" -temperature 0.8
```

That size has about 800,000 parameters and takes hours on a CPU; it has not been run to
the end here. `train.lua` lists all options at its top. `-float` uses single precision,
which is somewhat faster.

**Threads.** The tensors of a model this small are too little work to share out among many
threads, and with many threads a step gets slower, not faster: on a machine with 16 cores a
step of the default run took 31 ms with 4 threads and 1.4 seconds with 16. `train.lua`
therefore lets Torch use at most 4 threads (`-threads`). That setting does not reach the
threads of OpenBLAS, if Torch was built with it, so on a machine with many cores also set
the environment variable that both obey:

```
OMP_NUM_THREADS=4 lua train.lua
```

With Ravi, run the scripts the same way (`ravi train.lua`). The JIT compiler does not make
a difference: the time goes into the tensor operations.

## What to look at in the code

* `CausalSelfAttention:forward` in `gpt.lua` is the heart: the scores `q * k^T`, the mask
  that hides later positions (`maskedFill` with `-inf` before the `softmax`), and the
  weighted sum of the values.
* Torch7 has no matrix product for tensors of four dimensions, so the heads are folded
  into the batch: `B x T x C` becomes `(B*H) x T x D` and `bmm` does the work.
* `view` needs a contiguous tensor, as in PyTorch; hence the calls of `contiguous()` after
  `transpose` and `chunk`.
* The output layer and the table of character vectors share one matrix
  (`self.head.weight = self.tokenEmbedding.weight`).
* `x + self.positionEmbedding(positions)` adds a `T x C` tensor to a `B x T x C` one:
  autodiff broadcasts, which plain Torch7 tensors do not.
* In `train.lua` the training step is the same four lines as in PyTorch: forward,
  `zeroGrad`, `backward`, `step`.
