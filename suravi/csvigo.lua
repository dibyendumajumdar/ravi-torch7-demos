-- Stand-in for 'csvigo': loads a simple CSV file with a header line. Returns
-- one array per column. Quoted fields must not contain commas or line breaks.

csvigo = {}

function csvigo.load(filename)
   local names, columns
   for line in io.lines(filename) do
      local fields = {}
      for field in (line:gsub('\r$', '') .. ','):gmatch('([^,]*),') do
         fields[#fields + 1] = field:gsub('^"(.*)"$', '%1')
      end
      if not names then
         names, columns = fields, {}
         for _, name in ipairs(names) do columns[name] = {} end
      elseif line:find('%S') then
         for i, name in ipairs(names) do
            table.insert(columns[name], tonumber(fields[i]) or fields[i])
         end
      end
   end
   return columns
end

return csvigo
