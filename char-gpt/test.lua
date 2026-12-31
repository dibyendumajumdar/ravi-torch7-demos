-- Run from char-gpt with lua test.lua or ravi test.lua.
require 'torch'
local GPT = require 'gpt'
local text = require 'text'
local tester = torch.Tester()
local tests = torch.TestSuite()

function tests.batchWindows()
   local data = text.encode(('abc'):rep(340))
   local val = data.val
   tester:asserteq(val:size(1), 102)
   for _, block in ipairs{102, 128} do
      tester:assertErrorPattern(function() text.batch(val, 1, block) end,
         'blockSize', 'no space for the next character')
   end
   for _, block in ipairs{0, -1, 1.5} do
      tester:assertErrorPattern(function() text.batch(val, 1, block) end,
         'positive integer', 'invalid block size')
   end
   -- Only one starting position fits.
   local x, y = text.batch(val, 1, 101)
   tester:assertTensorEq(x[1], val:narrow(1, 1, 101), 0, 'input window')
   tester:assertTensorEq(y[1], val:narrow(1, 2, 101), 0, 'shifted target')
end

function tests.samplingTemperature()
   local model = GPT{vocabSize=3, blockSize=4, nLayer=1, nHead=1, nEmbd=4}
   model:eval()
   local context = torch.LongTensor{{1}}
   for _, temperature in ipairs{0, -1, 0/0, math.huge, -math.huge} do
      tester:assertErrorPattern(function() model:generate(context, 1, temperature) end,
         'temperature', 'invalid sampling temperature')
   end
   tester:asserteq(model:generate(context, 2):size(2), 3)
   tester:asserteq(model:generate(context, 2, 0.8):size(2), 3)
end

tester:add(tests)
tester:run()