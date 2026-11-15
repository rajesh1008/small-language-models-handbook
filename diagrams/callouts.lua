-- Classify callouts and sections so the Kindle CSS can colour them.
-- Every box keeps its visible text label; colour is never the only signal.
local kinds = {
  {"^Thought experiment", "thought"}, {"^Try it yourself", "try"},
  {"^Recent Research", "research"}, {"^Recent research", "research"},
  {"^Warning", "warning"}, {"^Where this bites", "bites"}, {"^Where This Bites", "bites"},
  {"^Note", "note"}, {"^Tip", "tip"}, {"^Sidebar", "sidebar"},
  {"^From the Field", "field"}, {"^From the field", "field"},
  {"^Where Experts Disagree", "experts"}, {"^Where experts disagree", "experts"},
  {"^For the Decision%-Maker", "decision"}, {"^For the decision%-maker", "decision"},
  {"^Checkpoint", "checkpoint"}, {"^Check your understanding", "checkpoint"},
}

local function lead_text(block)
  if block and (block.t == "Para" or block.t == "Plain") and block.content[1]
     and block.content[1].t == "Strong" then
    return pandoc.utils.stringify(block.content[1])
  end
  return nil
end

local function kind_of(text)
  if not text then return nil end
  for _, k in ipairs(kinds) do
    if text:match(k[1]) then return k[2] end
  end
  return nil
end

function BlockQuote(bq)
  local k = kind_of(lead_text(bq.content[1])) or "plain"
  return pandoc.Div(bq.content, pandoc.Attr("", {"callout", "callout-" .. k}))
end

function Para(p)
  local t = lead_text(p)
  if t and t:match("^Q%d+%.") then
    return pandoc.Div({p}, pandoc.Attr("", {"qa-q"}))
  end
  if t and t:match("^Checkpoint") then
    return pandoc.Div({p}, pandoc.Attr("", {"callout", "callout-checkpoint"}))
  end
  if p.content[1] and p.content[1].t == "Emph" then
    local e = pandoc.utils.stringify(p.content[1])
    if e:match("^A weak answer") then
      return pandoc.Div({p}, pandoc.Attr("", {"qa-weak"}))
    end
  end
  return nil
end

function Header(h)
  local t = pandoc.utils.stringify(h)
  if t:match("^Lab ") then table.insert(h.classes, "lab")
  elseif t:match("^The failure") then table.insert(h.classes, "failure")
  elseif t:match("^The recovery") or t:match("^Recovery") then table.insert(h.classes, "recovery")
  end
  return h
end

-- Wrap the Recap section body in a coloured box.
function Pandoc(doc)
  local out, i, blocks = {}, 1, doc.blocks
  while i <= #blocks do
    local b = blocks[i]
    if b.t == "Header" and b.level == 2 and pandoc.utils.stringify(b) == "Recap" then
      table.insert(b.classes, "recap-head")
      table.insert(out, b)
      local body = {}
      i = i + 1
      while i <= #blocks and not (blocks[i].t == "Header" and blocks[i].level <= 2) do
        table.insert(body, blocks[i]); i = i + 1
      end
      table.insert(out, pandoc.Div(body, pandoc.Attr("", {"callout", "callout-recap"})))
    else
      if b.t == "Header" and b.level == 2 and pandoc.utils.stringify(b):match("^Interview") then
        table.insert(b.classes, "interview-head")
      end
      table.insert(out, b); i = i + 1
    end
  end
  return pandoc.Pandoc(out, doc.meta)
end
