-- Nel PDF i blocchi a margine diventano citazioni nel corpo del testo
-- (la MiKTeX installata non gestisce marginnote).
if quarto.doc.is_format("latex") then
  return {
    Div = function(d)
      if d.classes:includes("column-margin") then
        return pandoc.BlockQuote(d.content)
      end
    end
  }
end
