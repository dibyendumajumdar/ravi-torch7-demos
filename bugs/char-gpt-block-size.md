# char-gpt accepts a block size that leaves no valid training or validation window

At 2d3de17 run this from `char-gpt` with Torch installed.

```lua
require 'torch'
local text = require 'text'
local data = text.encode(('abc'):rep(340))
print(data.val:size(1))
text.batch(data.val, 1, 128)
```

**Actual** This 1,020-byte corpus passes the file length check. The validation
split has 102 bytes, and `torch.random(1, -26)` raises a low-level range error.
The same problem occurs when the split length equals the block size.

**Expected** Explain which split is too short, its length and how many bytes
are needed before allocating the model. Direct batch calls should reject
invalid windows before allocating tensors or drawing random starts.

**Acceptance** For block size B each split needs at least B + 1 bytes
because targets are shifted by one. Accept the exact minimum and verify
the shifted targets. Reject non-positive and fractional block sizes.