# A forecasting bot for Metaculus FutureEval

This bot forecasts every open question of the Metaculus FutureEval seasonal tournament, on its own, using
several AI models. It runs on GitHub Actions or on Render, uses only the Python standard library, and needs two
keys: a Metaculus bot token and an OpenRouter key.

## How a question is forecast

1. **Free sources.** The bot reads the pages cited by the question (and the FRED series, if one is cited), and looks
   for similar play-money markets on Manifold.
2. **Independent research.** Two or three models from different makers each receive the question and these sources. Each
   one does its own web searches (each with a different search index), opens pages, then writes the facts, its
   reasoning and a forecast.
3. **Average.** The forecasts are averaged with fixed weights. Binary forecasts stay between 2% and 98%, every
   option keeps a small probability (1%, less when there are more than six options), and numeric forecasts keep at
   least 1% beyond each open bound.
4. **Posting.** The forecast is posted once, together with a private comment that holds the forecast and the models'
   reasoning. No forecast is ever revised, and no human sees or changes one before it is posted.

The bot does not use the community prediction, and the models are told not to look for forecasts of the same
question on Metaculus.

| Tier | Models | Expected cost per question |
|---|---|---|
| full | Gemini Helium (weight 2), Kimi K3.2 Flash, DeepSeek V4.1 Flash | $0.15 |
| economy | Gemini Helium (weight 2), Kimi K3.2 Flash | $0.125 |
| minimal | Kimi K3.2 Flash, DeepSeek V4.1 Flash | $0.055 |

The tier is chosen for each question from the money left on the key and the part of the season still to come.
If a model is unavailable, a substitute takes its place. If every call fails, one model forecasts without research.

Gemini Helium is first asked through Google's half-price queue, which may be slow. If the queue fails, or gives no answer
within 20 minutes, the same research is bought at full price. After three questions in a row lost in this way, the queue is
tried for one question in ten only, until it answers again. The log shows what each model really cost, and about how much was
lost in calls that failed.

## Limits that protect the owner

- The bot refuses to start unless the OpenRouter key has a spending limit that never resets, at most $50. That limit
  is enforced by OpenRouter, not by this code.
- After $0.45 spent on a question, no new research starts for it. Calls already under way finish, so a question
  can cost a little more than that in rare cases.
- A question that failed twice after being paid for is not tried again.
- The practice round (MiniBench, 11 to 24 January 2027) may use $6 at most.
- The log of each run is public on GitHub. It shows the cost and the state of each question, never a forecast, a
  model's answer or a key.
- If something needs attention (key refused, budget used up, question missed, AI model or search out of order, prices
  20% above the table, five days of the season without any forecast), the owner receives an e-mail: from GitHub, where the
  bot opens an issue, or from Render.
- From 22 to 31 January, the owner is also told if the money on the key cannot pay for the whole season (less than
  $18, with the cheapest models). **Raise it by 23 January 2027**: buy the credits first, then raise the limit of the
  *same* key ($50 at most). A new key would have to be given to the bot as well.

## Setup on GitHub

1. Put these files in a **public** repository: the pause between two runs is free only there. The folder `.github`
   is hidden on a Mac: in the Finder, press Cmd+Shift+. to see it. It must be uploaded too, and the upload page
   may leave it out without saying so. Check on the repository page: `.github` must hold `alert.sh` and a folder
   `workflows` with three files, and the *Actions* tab must list Forecast, Restart and Try. If a file is missing, use *Add
   file > Create new file*, type its full path as the name (`.github/workflows/forecast.yml`) and paste its content.
2. On OpenRouter, buy the credits a few days before the first use: they can take an hour to appear, and new
   accounts have lower limits for a few days. Keep automatic top-up off. Create a key with a spending limit equal to
   the credits bought ($50 at most) that never resets, and an expiry date after 3 May 2027, if any.
3. Add two repository secrets (*Settings > Secrets and variables > Actions*): `METACULUS_TOKEN` (the token of the
   bot account, not of the human account) and `OPENROUTER_API_KEY`.
4. Create an environment called `pause` (*Settings > Environments*) with a wait timer of 12 minutes. The bot starts its
   own next run, and this timer is the pause between two runs. It uses no machine time.
5. In the *Actions* tab, run **Try** three times: with `check` (spends nothing), with `test` (one unscored question of
   each type, $0.60 to $0.85 in all, up to $1.25 if the queue is slow), and with `alarm`. The last one must send you an
   e-mail; close the test issue afterwards, because an alert about a real problem is added to the open issue.
6. In *Settings > Secrets and variables > Actions*, open the tab *Variables* (not *Secrets*) and add `BOT_ON` with the
   value `yes`. Then run **Forecast** once: it must be shown as in progress. If it is marked as skipped, `BOT_ON` is
   in the wrong place.

**To stop the bot**, set `BOT_ON` to `no`; a run in progress finishes first. To start it again, set `BOT_ON` to `yes`
and run **Forecast** once: GitHub may start **Restart** only two or three times a day. The bot stops by itself after
3 May 2027.

**Once a week**, open the *Actions* tab. The newest run of **Forecast** must be less than four hours old and not
skipped, and **Restart** must not be marked as disabled. Otherwise enable **Restart**, then run **Forecast** once. This is
the only check that does not depend on GitHub Actions itself. The line `So far` of each log counts the forecasts posted and
the questions missed since the date it gives: the count starts again each time **Restart** has to start the bot.

**Twice during the season, around 20 February and around 10 April**, make any small commit, for example a word in this
file. GitHub disables **Restart** in a public repository after 60 days without a commit.

## Setup on Render

GitHub sometimes gives no machine to Actions for hours, while questions stay open three hours. The bot can run as
a cron job on [Render](https://render.com) instead, for about $1 a month. **Never in both places at once**: both would
pay for the same questions. On GitHub, `BOT_ON` must then be absent or `no`.

1. Create the account and add a payment card (*Billing*). In *Integrations > Notifications*, the destination must be
   *Email* and the level *Only failure notifications*.
2. Create a **Key Value** instance of the free size. A cron job keeps no file, so the little that one run tells the
   next one is stored there. Copy its *internal* address (`redis://...`).
3. Create a **Cron Job** from this repository, in the same region as the Key Value instance:

   | Field | Value |
   |---|---|
   | Language | Python 3 |
   | Build command | `python3 -B -m unittest discover -t . -s tests` |
   | Command | `python3 -B on_render.py` |
   | Schedule | `0 0 29 2 *` for now: a date that does not come before 2028, so that only you start the runs of step 5 |
   | Size | the smallest |

4. Give it four environment variables: `METACULUS_TOKEN`, `OPENROUTER_API_KEY` (step 2 of *Setup on GitHub* gives its
   limit), `MEMORY_URL` (the address copied just above, in step 2) and `BOT_MODE`.
5. Give `BOT_MODE` these values, one after the other. Each time: *Environment > Edit*, *Save and apply on next run*,
   *Trigger Run*, then read the log. It can take a minute to appear, and its first line must name the right mode.

   | Value | What must happen |
   |---|---|
   | `alarm` | the run is marked as failed **and an e-mail arrives** (look in the spam folder too) |
   | `check` | spends nothing; the run is not marked as failed, and its log says that the memory answers and that the token and the key are accepted |
   | `price` | 2 or 3 cents, once a day at most; the log shows the bill of one short search by the main model |
   | `test` | $0.60 to $0.85 in all, once a day at most; the log shows one question of each type posted. If Google's queue is slow, it takes half an hour and up to $1.25: leave it alone |
   | `run` | nothing before the first day of the practice round: the bot waits for it by itself |

6. Leave `BOT_MODE` on `run` and set the schedule to `3,18,33,48 * * * *`. An hour later, the page *Runs* must show
   runs that started by themselves, and their log must begin with `Mode: run`.

**For another `test` or `price` later**, leave this schedule alone: change `BOT_MODE`, read the log of the next run (it
starts by itself within 15 minutes), then put `run` back. If you forget, an e-mail says so every day.

**What applies a change.** A variable of the cron job: *Save and apply on next run*; *Save only* is not enough. The code,
or a variable kept in an environment group: *Deploys > Manual Build*, which takes the latest commit and starts at once.
Never use *Trigger Run* while a run is going: Render cancels that run.

**The alarm.** Render sends an e-mail when a run ends with an error. The bot makes a run fail only when there is something
to tell, at most once a day for each kind of problem (`alarm`, and a `check` that finds something wrong, fail every
time), and the log of that run says what it is (`TO THE OWNER`). So judge a run by its log, not by its colour: later on
the same day, the same problem only shows as `Already told`. A failed run without any line `TO THE OWNER` was cut short,
by Render or by the 90-minute limit of the bot. There is nothing to do then: the next run takes over. If several runs of
the same day end like this, something stops every run: read the last lines of the log. Render keeps the logs for 7 days.

**Once a week**, open the page *Runs*: the newest run must have started less than two hours ago. The log of the newest
finished run must begin with `Mode: run` and hold no line with `TO THE OWNER` or `Already told`. From the first day of the
practice round, it ends with a line `So far`: the forecasts posted and the questions missed since the start (the season
starts from zero again), and the time of the last forecast, which must be less than five days old during the season. In a
practice round, most questions open during the first days. If the date after `since` is later than the first day, the
memory was erased on that day and the count started again. The forecasts of a run that was cut short are not counted. No
e-mail comes if Render stops starting the runs, so this is the only check of that.

**To stop the bot**, set `BOT_MODE` to `off` (*Save and apply on next run*), or suspend the cron job. After 3 May 2027,
delete it: Render charges for it every month.

## Files

| File | Role |
|---|---|
| `bot.py` | the four modes: `check`, `price`, `test`, `run` |
| `forecaster/config.py` | every setting: dates, models, prices, limits |
| `forecaster/pipeline.py` | one question from start to finish |
| `forecaster/prompts.py`, `answers.py` | what the models are asked, how their answers are read and averaged |
| `forecaster/distribution.py` | percentiles turned into the curve Metaculus expects |
| `forecaster/budget.py` | choice of the tier |
| `forecaster/llm.py`, `metaculus.py`, `sources.py` | OpenRouter, Metaculus and free web sources |
| `.github/workflows/` | `forecast` (the chain of runs), `restart` (hourly safety net), `try` (by hand: `check`, `price`, `test`, `alarm`) |
| `.github/alert.sh` | turns a problem into a GitHub issue |
| `on_render.py` | the bot as a cron job on Render: modes, memory, alarm |

Tests, without any key or network: `python3 -B -m unittest discover -t . -s tests`
