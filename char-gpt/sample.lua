--[[
Writes text with a model saved by train.lua.

   lua sample.lua <file> [options]

   -n 500             characters to write
   -start <text>      the beginning of the text (default: a line break, or the first
                      character the model knows)
   -temperature 1     positive and finite, below 1 favours likely characters
   -topK 0            if above 0: only the k most likely characters are considered
   -seed 1            seed of the random numbers
]]
require 'torch'
local GPT = require 'gpt'
local text = require 'text'

local file = assert(arg and arg[1], 'usage: lua sample.lua <file> [-n 500] [-start text] [-temperature 1] [-topK 0] [-seed 1]')
local opt = { n = 500, temperature = 1, topK = 0, seed = 1 }
do
   local i = 2
   while arg[i] do
      local name = arg[i]:match('^%-(%a+)$')
      if name == 'start' then
         opt.start = assert(arg[i + 1], 'a text is needed after -start')
      elseif name and opt[name] then
         opt[name] = assert(tonumber(arg[i + 1]), 'a number is needed after ' .. arg[i])
      else
         error('unknown option ' .. arg[i])
      end
      i = i + 2
   end
end

local saved = torch.load(file)
local model = GPT(saved.config)
if saved.float then
   model:float()
end
model:loadStateDict(saved.state)
model:eval()

-- as in train.lua: with tensors this small more threads make it slower
if torch.getnumthreads() > 4 then torch.setnumthreads(4) end
torch.manualSeed(opt.seed)
local start = opt.start
if not start then
   start = saved.chars[1]
   for _, c in ipairs(saved.chars) do
      if c == '\n' then start = c end
   end
end
local context = text.numbers(saved.chars, start)
local out = model:generate(context, opt.n, opt.temperature, opt.topK > 0 and opt.topK or nil)
print(text.decode(saved.chars, out))
