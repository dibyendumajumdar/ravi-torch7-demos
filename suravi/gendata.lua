-- Makes small synthetic datasets in the formats that the examples load, because
-- the original downloads are gone. Each class has its own bright rectangle on a
-- noisy background, so a model can learn it quickly.
-- Files that already exist are kept, so this never replaces a real dataset.
--
-- Run it from the top folder of this repository:
--    ravi suravi/gendata.lua

require 'torch'
require 'paths'

torch.manualSeed(7)

-- n images of 32x32 with 10 classes; labels are 1 to 10
local function make(n, channels)
   local data = torch.ByteTensor(n, channels, 32, 32)
   local labels = torch.ByteTensor(n)
   for i = 1, n do
      local class = (i - 1) % 10 + 1
      local picture = torch.rand(channels, 32, 32):mul(90)
      local row = 3 * ((class - 1) % 5) + 2
      local column = class > 5 and 18 or 3
      picture[{ {}, {row, row + 4}, {column, column + 9} }]:add(150)
      data[i] = picture:byte()
      labels[i] = class
   end
   return data, labels
end

local function save(filename, create, mode)
   if paths.filep(filename) then
      print('keeping  ' .. filename)
      return
   end
   local dir = paths.dirname(filename)
   if not paths.dirp(dir) then paths.mkdir(dir) end
   torch.save(filename, create(), mode or 'ascii')
   print('created  ' .. filename)
end

local function mnist(dir)
   for _, set in ipairs{ {'train', 2000}, {'test', 1000} } do
      save(dir .. '/mnist.t7/' .. set[1] .. '_32x32.t7', function()
         local data, labels = make(set[2], 1)
         return {data = data, labels = labels}
      end)
   end
end

local function housenumbers(dir)
   for _, set in ipairs{ {'train', 300}, {'test', 100}, {'extra', 50} } do
      save(dir .. '/' .. set[1] .. '_32x32.t7', function()
         local data, labels = make(set[2], 3)
         return {X = data, y = labels:view(1, -1):clone()}
      end)
   end
end

local function cifar(dir)
   for _, name in ipairs{'data_batch_1', 'data_batch_2', 'data_batch_3', 'data_batch_4', 'data_batch_5', 'test_batch'} do
      save(dir .. '/cifar-10-batches-t7/' .. name .. '.t7', function()
         local data, labels = make(100, 3)
         return {data = data:view(100, -1):t():clone(), labels = (labels - 1):view(1, -1):clone()}
      end)
   end
end

-- faces are label 1, backgrounds are label 2
local function faces(dir)
   save(dir .. '/face-dataset.t7', function()
      local n = 1500
      local data, labels = torch.rand(n, 3, 32, 32):mul(0.3), torch.Tensor(n)
      for i = 1, n do
         labels[i] = i % 3 == 0 and 1 or 2
         if labels[i] == 1 then data[{ i, {}, {8, 24}, {8, 24} }]:add(0.7) end
      end
      return {data = data, labels = labels}
   end, 'binary')
end

mnist('train-a-digit-classifier')
cifar('train-on-cifar')
housenumbers('train-on-housenumbers')
faces('train-face-detector')
