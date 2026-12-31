--[[
The text to learn from, as numbers.

   local text = require 'text'
   local data = text.load(file)       -- or text.load() for a made-up text

data.train and data.val are LongTensors of character numbers (from 1), data.chars is the
list of the characters in use, data.vocabSize their number. Characters are bytes: a text
in UTF-8 works, a letter outside ASCII then counts as two or more characters.
]]
local text = {}

--[[ A made-up text for trying things out when no file is given: simple sentences from a
few words. It has enough structure to see the model learn (spelling, which word can
follow which, the full stop and the capital after it) and is the same on every run. ]]
function text.synthetic(nSentences)
   local generator = torch.Generator()
   torch.manualSeed(generator, 1234)
   local function pick(list)
      return list[torch.random(generator, 1, #list)]
   end
   local subjects = { 'the cat', 'a dog', 'the old man', 'my sister', 'the king', 'a small bird', 'the teacher', 'our neighbour' }
   local verbs = { 'sees', 'likes', 'follows', 'finds', 'calls', 'paints', 'remembers', 'greets' }
   local objects = { 'the river', 'a red house', 'the moon', 'an apple', 'the garden', 'a long road', 'the sea', 'a quiet town' }
   local endings = { '', '', ' in the morning', ' at night', ' every day', ' with joy', ' again' }
   local joins = { ' and ', ', but ', ' while ' }
   local parts = {}
   for _ = 1, nSentences or 1500 do
      local function clause()
         return pick(subjects) .. ' ' .. pick(verbs) .. ' ' .. pick(objects) .. pick(endings)
      end
      local sentence = clause()
      if torch.random(generator, 1, 3) == 1 then
         sentence = sentence .. pick(joins) .. clause()
      end
      parts[#parts + 1] = sentence:sub(1, 1):upper() .. sentence:sub(2) .. '.'
   end
   return table.concat(parts, ' ')
end

-- Turns a string into the tables described at the top. The last tenth is kept for
-- validation.
function text.encode(s)
   local present = {}
   for i = 1, #s do
      present[s:byte(i)] = true
   end
   local chars, number = {}, {}
   for b = 0, 255 do
      if present[b] then
         chars[#chars + 1] = string.char(b)
         number[b] = #chars
      end
   end
   local all = torch.LongTensor(#s)
   for i = 1, #s do
      all[i] = number[s:byte(i)]
   end
   local nTrain = math.floor(#s * 0.9)
   return {
      chars = chars,
      vocabSize = #chars,
      train = all:narrow(1, 1, nTrain),
      val = all:narrow(1, nTrain + 1, #s - nTrain),
   }
end

function text.load(file)
   local s
   if file then
      local f = assert(io.open(file, 'rb'))
      s = f:read('a')
      f:close()
      assert(#s > 1000, 'the text is too short')
   else
      s = text.synthetic()
   end
   return text.encode(s)
end

-- The string for a tensor of character numbers.
function text.decode(chars, numbers)
   local flat = numbers:contiguous():view(-1)
   local out = {}
   for i = 1, flat:size(1) do
      out[i] = chars[flat[i]]
   end
   return table.concat(out)
end

-- The character numbers of a string, as a 1 x n LongTensor; characters the model has
-- never seen are an error.
function text.numbers(chars, s)
   local number = {}
   for i, c in ipairs(chars) do number[c] = i end
   local out = torch.LongTensor(1, #s)
   for i = 1, #s do
      local n = number[s:sub(i, i)]
      assert(n, 'the character "' .. s:sub(i, i) .. '" is not in the text the model was trained on')
      out[1][i] = n
   end
   return out
end

-- A full input window needs one more byte for its final target.
function text.checkBlockSize(data, blockSize, name)
   assert(type(blockSize) == 'number' and blockSize > 0 and blockSize % 1 == 0,
          'blockSize must be a positive integer')
   if data:nElement() <= blockSize then
      error(string.format('%s has %d bytes, blockSize %d needs at least %d bytes',
         name or 'data', data:nElement(), blockSize, blockSize + 1))
   end
end

--[[ A random batch: `batchSize` rows of `blockSize` characters starting at random places,
and the same rows moved on by one character, which are what the model has to predict. ]]
function text.batch(data, batchSize, blockSize)
   text.checkBlockSize(data, blockSize)
   local x = torch.LongTensor(batchSize, blockSize)
   local y = torch.LongTensor(batchSize, blockSize)
   local last = data:size(1) - blockSize
   for i = 1, batchSize do
      local start = torch.random(1, last)
      x[i]:copy(data:narrow(1, start, blockSize))
      y[i]:copy(data:narrow(1, start + 1, blockSize))
   end
   return x, y
end

return text
