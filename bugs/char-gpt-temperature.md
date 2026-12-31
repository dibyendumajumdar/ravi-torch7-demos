# char-gpt accepts invalid sampling temperatures

At 2d3de17 run this from `char-gpt` with autodiff installed.

```lua
require 'torch'
local GPT = require 'gpt'
local m = GPT{vocabSize=3, blockSize=4, nLayer=1, nHead=1, nEmbd=4}
m:eval()
m:generate(torch.LongTensor{{1}}, 1, 0)
```

**Actual** Zero temperature divides the logits by zero and sampling can
fail inside multinomial with an invalid distribution. A negative temperature
reverses the ordering of logits. The command line accepts these values too.

**Expected** Reject invalid temperatures with an actionable error before
generation. Keep the default of 1 when omitted.

**Acceptance** Reject zero, negative, NaN and infinite temperatures.
Positive finite values and the default still generate the requested number
of characters. Cover both the model API and sampling command.