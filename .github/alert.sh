#!/usr/bin/env bash
# Tell the owner about alert.txt through a GitHub issue; GitHub then sends an e-mail.
# If an issue is already open, comment on it when something is new, or once a day at most.
set -eu
[ -s alert.txt ] || exit 0
cat alert.txt
export GH_REPO="$GITHUB_REPOSITORY"

# One error of GitHub must not lose an alert.
again() {
  for try in 1 2 3 4 5; do
    if "$@"; then return 0; fi
    sleep "${PAUSE:-30}"
  done
  return 1
}

message() {
  echo "@$GITHUB_REPOSITORY_OWNER the forecasting bot needs attention:"
  echo
  cat alert.txt
  echo
  echo "Run: $GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
  echo
  echo "Close this issue once it is fixed; a new one is opened if the problem comes back."
}

gh label create bot-alert --color B60205 --force > /dev/null || true
number=$(again gh issue list --label bot-alert --state open --limit 1 --json number --jq '.[0].number // empty')
if [ -z "$number" ]; then
  message > issue.txt
  again gh issue create --title "The forecasting bot needs attention" --label bot-alert --body-file issue.txt
  exit 0
fi

# Only what the bot itself wrote counts: anyone can comment in a public repository.
again gh issue view "$number" --json body,createdAt,comments > told.json
own='[{body, createdAt}] + [.comments[] | select(.author.login | test("^(app/)?github-actions(\\[bot\\])?$"))]'
jq -r "$own | .[].body" told.json | tr -d '\r' > told.txt
quiet=$(jq "$own | (now - (map(.createdAt | fromdateiso8601) | max)) > 86400" told.json)
fresh=no
while IFS= read -r line; do
  [ -z "$line" ] || grep -qxF -- "$line" told.txt || fresh=yes
done < alert.txt
if [ "$fresh" = "yes" ] || [ "$quiet" = "true" ]; then
  message > issue.txt
  again gh issue comment "$number" --body-file issue.txt
else
  echo "Already told in issue $number less than a day ago."
fi
