def forward_tests:
  (if type == "array" then .[] else . end)
  | if type == "string" then . else error("forward test names must be strings") end;
