--[[
Trains a small GPT on the characters of a text, then prints a sample of what it writes.

   lua train.lua [options]

   -data <file>        the text to learn from; without it a made-up text is used
   -nLayer 2           number of blocks
   -nHead 2            attention heads in a block
   -nEmbd 64           size of the vectors
   -blockSize 32       how many characters the model looks back
   -dropout 0          dropout probability
   -batchSize 16       rows in a batch
   -iters 300          training steps
   -lr 0.003           learning rate (it rises over the first tenth of the steps, then
                       falls along a cosine to a tenth of this)
   -weightDecay 0.1    weight decay for the matrices
   -clip 1             largest norm of the gradient; 0 for no clipping
   -evalInterval 100   how often the loss on both parts of the text is measured
   -evalBatches 10     batches used for each such measurement
   -sample 200         characters to write at the end
   -float              use single precision
   -threads 4          the most threads Torch may use (0: leave it as it is). With the small
                       tensors of this model more threads make it slower, a lot
                       slower when there are many.
   -seed 1             seed of the random numbers
   -save <file>        save the model here at the end (see sample.lua)

The sizes above are small so that a run takes a minute. A model that writes plausible
English needs a real text of a megabyte or so and something like
   -nLayer 4 -nHead 4 -nEmbd 128 -blockSize 64 -batchSize 32 -iters 5000 -lr 0.001 -dropout 0.1
which takes hours on a CPU.
]]
require 'torch'
local ad = require 'autodiff'
local GPT = require 'gpt'
local text = require 'text'

local opt = {
   nLayer = 2, nHead = 2, nEmbd = 64, blockSize = 32, dropout = 0, batchSize = 16, iters = 300,
   lr = 0.003, weightDecay = 0.1, clip = 1, evalInterval = 100, evalBatches = 10, sample = 200, seed = 1, threads = 4,
   float = false,
}
do
   local i = 1
   while arg and arg[i] do
      local name = arg[i]:match('^%-(%a+)$')
      if name == 'float' then
         opt.float = true
         i = i + 1
      elseif name == 'data' or name == 'save' then
         opt[name] = assert(arg[i + 1], 'a file name is needed after ' .. arg[i])
         i = i + 2
      elseif name and type(opt[name]) == 'number' then
         opt[name] = assert(tonumber(arg[i + 1]), 'a number is needed after ' .. arg[i])
         i = i + 2
      else
         error('unknown option ' .. arg[i])
      end
   end
end

if opt.threads > 0 and torch.getnumthreads() > opt.threads then
   torch.setnumthreads(opt.threads)
end
torch.manualSeed(opt.seed)
local data = text.load(opt.data)
text.checkBlockSize(data.train, opt.blockSize, 'training split')
text.checkBlockSize(data.val, opt.blockSize, 'validation split')
print(string.format('%d characters of text, %d different ones', data.train:size(1) + data.val:size(1), data.vocabSize))

local config = {
   vocabSize = data.vocabSize, blockSize = opt.blockSize,
   nLayer = opt.nLayer, nHead = opt.nHead, nEmbd = opt.nEmbd, dropout = opt.dropout,
}
local model = GPT(config)
if opt.float then
   model:float()
end
print(string.format('%d parameters', model:numParameters()))

local decay, noDecay = model:decayGroups()
local optimizer = ad.optim.AdamW({
   { params = decay, weightDecay = opt.weightDecay },
   { params = noDecay, weightDecay = 0 },
}, { lr = opt.lr, betas = { 0.9, 0.99 } })
local parameters = model:parameters()

-- the learning rate for a step: a linear rise, then half a cosine down to a tenth
local warmup = math.max(1, math.floor(opt.iters / 10))
local function learningRate(step)
   if step <= warmup then
      return opt.lr * step / warmup
   end
   local progress = (step - warmup) / math.max(1, opt.iters - warmup)
   return opt.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
end

-- the mean loss over some batches, without dropout and without recording
local function estimate(part)
   model:eval()
   local total = 0
   ad.noGrad(function()
      for _ = 1, opt.evalBatches do
         local x, y = text.batch(part, opt.batchSize, opt.blockSize)
         local _, loss = model(x, y)
         total = total + loss:item()
      end
   end)
   model:train()
   return total / opt.evalBatches
end

print(string.format('before training: training loss %.4f, validation loss %.4f (a guess at random gives %.4f)',
   estimate(data.train), estimate(data.val), math.log(data.vocabSize)))

local timer = torch.Timer()
model:train()
for step = 1, opt.iters do
   optimizer:setLr(learningRate(step))
   local x, y = text.batch(data.train, opt.batchSize, opt.blockSize)
   local _, loss = model(x, y)
   optimizer:zeroGrad()
   loss:backward()
   if opt.clip > 0 then
      ad.nn.clipGradNorm(parameters, opt.clip)
   end
   optimizer:step()
   if step % opt.evalInterval == 0 or step == opt.iters then
      print(string.format('step %d: training loss %.4f, validation loss %.4f, %.0f ms a step',
         step, estimate(data.train), estimate(data.val), timer:time().real / step * 1000))
   end
end

local final = estimate(data.val)
print(string.format('final validation loss: %.4f', final))

if opt.sample > 0 then
   model:eval()
   -- start from the first character of the validation text
   local start = data.val:narrow(1, 1, 1):view(1, 1)
   print('--- sample ---')
   print(text.decode(data.chars, model:generate(start, opt.sample)))
   print('--------------')
end

if opt.save then
   torch.save(opt.save, { config = config, chars = data.chars, state = model:stateDict(), float = opt.float })
   print('saved to ' .. opt.save)
end
