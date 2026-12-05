def forward_tests:
  if type == "string" then .
  elif type == "array" then
    .[] | if type == "string" then . else error("forward test names must be strings") end
  else error("forward must be a string or array of strings")
  end;
