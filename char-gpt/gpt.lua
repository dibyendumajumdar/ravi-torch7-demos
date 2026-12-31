--[[
A small GPT: a transformer that predicts the next character of a text.

It is written with the autodiff package (Variables with backward(), modules in the shape
of PyTorch), so the code reads much like a PyTorch model. Differences to keep in mind:
indexes and dimensions count from 1, methods are called with a colon, and `*` between
two tensors is the matrix product.

   local GPT = require 'gpt'
   local model = GPT{ vocabSize = 65, blockSize = 64, nLayer = 4, nHead = 4, nEmbd = 128, dropout = 0.1 }
   local logits, loss = model(inputs, targets)

The shapes in the comments use B for the batch size, T for the number of characters in a
row (at most blockSize), C for nEmbd and V for vocabSize.
]]
local ad = require 'autodiff'
local nn, F = ad.nn, ad.functional

----------------------------------------------------------------------
-- Self-attention with several heads. Each position looks at itself and at the positions
-- before it, never at later ones: that is what "causal" means.
----------------------------------------------------------------------
local CausalSelfAttention, parent = ad.class('CausalSelfAttention', nn.Module)

function CausalSelfAttention:__init(config)
   parent.__init(self)
   assert(config.nEmbd % config.nHead == 0, 'nEmbd must be a multiple of nHead')
   self.nHead = config.nHead
   -- query, key and value for all heads from one linear layer
   self.qkv = nn.Linear(config.nEmbd, 3 * config.nEmbd)
   self.proj = nn.Linear(config.nEmbd, config.nEmbd)
   self.attnDropout = nn.Dropout(config.dropout)
   self.residDropout = nn.Dropout(config.dropout)
   -- 1 above the diagonal: the places a position must not look at. A plain tensor, so
   -- it is not a parameter.
   self.mask = torch.triu(torch.ones(config.blockSize, config.blockSize), 1):byte()
end

function CausalSelfAttention:forward(x)
   local B, T, C = x:size(1), x:size(2), x:size(3)
   local H = self.nHead
   local D = C / H

   -- B x T x C  ->  (B*H) x T x D : every head becomes an entry of the batch
   local function heads(t)
      return t:contiguous():view(B, T, H, D):transpose(2, 3):contiguous():view(B * H, T, D)
   end
   local q, k, v = table.unpack(self.qkv(x):chunk(3, -1))
   q, k, v = heads(q), heads(k), heads(v)

   -- how much each position attends to each other one: (B*H) x T x T
   local att = q:bmm(k:transpose(2, 3)) / math.sqrt(D)
   local mask = self.mask:narrow(1, 1, T):narrow(2, 1, T)
   att = att:maskedFill(mask, -math.huge)
   att = self.attnDropout(F.softmax(att, -1))

   -- the weighted sum of the values, and the heads side by side again: B x T x C
   local y = att:bmm(v):view(B, H, T, D):transpose(2, 3):contiguous():view(B, T, C)
   return self.residDropout(self.proj(y))
end

----------------------------------------------------------------------
-- The feed-forward part of a block
----------------------------------------------------------------------
local MLP, mlpParent = ad.class('MLP', nn.Module)

function MLP:__init(config)
   mlpParent.__init(self)
   self.fc = nn.Linear(config.nEmbd, 4 * config.nEmbd)
   self.proj = nn.Linear(4 * config.nEmbd, config.nEmbd)
   self.dropout = nn.Dropout(config.dropout)
end

function MLP:forward(x)
   return self.dropout(self.proj(F.gelu(self.fc(x))))
end

----------------------------------------------------------------------
-- A block: attention, then the feed-forward part, each added to its input
----------------------------------------------------------------------
local Block, blockParent = ad.class('Block', nn.Module)

function Block:__init(config)
   blockParent.__init(self)
   self.ln1 = nn.LayerNorm(config.nEmbd)
   self.attn = CausalSelfAttention(config)
   self.ln2 = nn.LayerNorm(config.nEmbd)
   self.mlp = MLP(config)
end

function Block:forward(x)
   x = x + self.attn(self.ln1(x))
   x = x + self.mlp(self.ln2(x))
   return x
end

----------------------------------------------------------------------
-- The model
----------------------------------------------------------------------
local GPT, gptParent = ad.class('GPT', nn.Module)

function GPT:__init(config)
   gptParent.__init(self)
   for _, name in ipairs{ 'vocabSize', 'blockSize', 'nLayer', 'nHead', 'nEmbd' } do
      assert(config[name], 'the configuration needs ' .. name)
   end
   config.dropout = config.dropout or 0
   self.config = config
   self.tokenEmbedding = nn.Embedding(config.vocabSize, config.nEmbd)
   self.positionEmbedding = nn.Embedding(config.blockSize, config.nEmbd)
   self.dropout = nn.Dropout(config.dropout)
   self.blocks = nn.ModuleList()
   for _ = 1, config.nLayer do
      self.blocks:add(Block(config))
   end
   self.lnFinal = nn.LayerNorm(config.nEmbd)
   self.head = nn.Linear(config.nEmbd, config.vocabSize, { bias = false })

   -- Initial values: small normal weights and zero biases; the layers that write into
   -- the sum running through the blocks start smaller, the more blocks there are.
   self:apply(function(m)
      if m.__name == 'Linear' or m.__name == 'Embedding' then
         m.weight.data:normal(0, 0.02)
         if m.bias then m.bias.data:zero() end
      end
   end)
   for _, block in ipairs(self.blocks) do
      local std = 0.02 / math.sqrt(2 * config.nLayer)
      block.attn.proj.weight.data:normal(0, std)
      block.mlp.proj.weight.data:normal(0, std)
   end
   -- The output layer shares its weights with the table of characters: both are V x C.
   self.head.weight = self.tokenEmbedding.weight
end

--[[ inputs: B x T character numbers (a LongTensor). Returns the logits, B x T x V: for
every position the scores of the character that follows. With targets (B x T, the
characters that do follow) the cross entropy loss is returned as well. ]]
function GPT:forward(inputs, targets)
   local T = inputs:size(2)
   assert(T <= self.config.blockSize, 'the row is longer than blockSize')
   local positions = torch.range(1, T):long()
   -- B x T x C plus T x C: the position vectors are added to every row of the batch
   local x = self.tokenEmbedding(inputs) + self.positionEmbedding(positions)
   x = self.dropout(x)
   for _, block in ipairs(self.blocks) do
      x = block(x)
   end
   local logits = self.head(self.lnFinal(x))
   local loss
   if targets then
      loss = F.crossEntropy(logits, targets)
   end
   return logits, loss
end

--[[ Continues a text. context: 1 x T character numbers. Returns it with n characters
added, each drawn from the probabilities the model gives. A temperature below 1 makes
likely characters more likely; topK keeps only the k most likely ones. ]]
function GPT:generate(context, n, temperature, topK)
   if temperature == nil then temperature = 1 end
   assert(type(temperature) == 'number' and temperature > 0 and temperature < math.huge,
          'temperature must be a finite positive number')
   local blockSize = self.config.blockSize
   local out = context:clone()
   ad.noGrad(function()
      for _ = 1, n do
         local T = out:size(2)
         local window = T <= blockSize and out or out:narrow(2, T - blockSize + 1, blockSize)
         local logits = self:forward(window)
         -- the scores at the last position: 1 x V
         local last = logits:select(2, -1) / temperature
         if topK and topK < last:size(2) then
            local kth = last:topk(topK, 2, true):min()
            last = last:maskedFill(last:lt(kth), -math.huge)
         end
         local probabilities = F.softmax(last, -1)
         local nextChar = probabilities:multinomial(1)        -- 1 x 1
         out = torch.cat(out, nextChar.data, 2)
      end
   end)
   return out
end

-- Two lists of parameters: matrices, which get weight decay, and the rest (biases and
-- the parameters of the layer normalisations), which do not.
function GPT:decayGroups()
   local decay, noDecay = {}, {}
   for _, p in ipairs(self:parameters()) do
      if p.data:dim() >= 2 then
         decay[#decay + 1] = p
      else
         noDecay[#noDecay + 1] = p
      end
   end
   return decay, noDecay
end

return GPT
