# How the CBC Forecast is made and tested

The CBC Forecast predicts, before a Christmas Bird Count, which species the count will find, how many of each it will see, and how many species it will find in all. It covers the full count circle, 15 miles across, the same area the count's results cover. It runs for any count circle, from that circle's Audubon CBC raw data download. Bloomington, Minnesota is the example run: its forecast is the one on [bloomingtoncbc.org's forecast page](https://bloomingtoncbc.org/cbc-forecast/). This document is for a technical reader who wants to check how that works: where the data comes from and how it's cleaned, what the two models are, how they're validated, which inputs earned a place and which didn't, and where the method is weak.

Every number below is Bloomington's, over the 58 counts from 1968 to 2025 that the models score. They come from a fit on the MOU's published CBC results for Bloomington, made before the Audubon download became the base data, so a refit on the download gives somewhat different numbers. The weather detail results instead come from a fit on the download (see [Weather one input at a time](#weather-one-input-at-a-time-1)). The files behind them are in [`results/`](../results/), and `uv run cbc-forecast fit-model` writes them again from the database (see the [README](../README.md#fit-the-weather-model) for setup and commands).

## Data sources and cleaning

### Bird counts

The base data is the user's own Audubon CBC raw data download, requested on [Audubon's CBC data page](https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data). The forecast reads one circle's rows from it: for each count, the count date, each species with the number seen (a species seen only in count week is marked so), the circle's center, the weather the counters recorded, and effort. Effort is the field counters, the party hours summed over each kind of travel, the miles on foot and by car, and the hours and miles at feeders and owling. The models use the counters, and the other measures are tested as inputs under [Effort on count day](#effort-on-count-day).

Supplements only add counts newer than the download's last count; a count the download has always comes from the download. For Bloomington, the supplement is the MOU's published CBC results ([Minnesota Ornithologists' Union](https://moumn.org/CBC/)). A circle can also add its compiler's own report files for a count Audubon hasn't published yet.

Every forecast built from the download carries Audubon's credit line and its requested citation, "National Audubon Society (year). The Christmas Bird Count Historical Results [Online]. Available https://www.christmasbirdcount.org [date accessed]", with the day the compiler received the download as the date accessed. The MOU's credit follows, labeled as a supplement.

The fit behind this document's numbers loaded Bloomington's history from the MOU's published CBC results alone, with the MOU's mark for each species and year (occasional, rare, or a first winter record for the county). The cleaning and participant steps below are those of that load, and they still apply to the MOU's counts added as a supplement.

Cleaning the MOU's published results:

- Each year's results page is the source, since only it gives the count date and the count week flag. The circle's all-years species table is read as well, and every species and year is checked with the results pages. Any difference stops the load and names the species, the year, and both numbers, so a page parsed wrong never stores wrong numbers.
- Species names go through one mapping file, [`species_names.csv`](../src/cbc_forecast/cbc_results/species_names.csv), so a form like `Redpoll (Hoary)` counts as `Redpoll` and an older name like `Herring Gull` as `American Herring Gull`. A name not in the file is listed at the end of the load so it can be added.
- Entries not identified to species, like `gull sp.`, don't count as a species found.
- 1966 has no count date and no participant count, so it's left out.

### Participants

From the Audubon download, participants are its field counters, and the download adds party hours and five more effort measures, tested below under [Effort on count day](#effort-on-count-day). The MOU's published results give no party hours and no turnout table, so for the MOU's counts the participant count per year comes from the species charts on the circle's results: each chart has a second line for the number of participants. That's read from the chart's own axis labels, starting with the species seen in the most years and adding species until every year has a value. Two charts that disagree on a year stop the load.

The chart adds one participant value for each time the MOU's weather summary lists a count, so a year listed twice shows double. The loader divides each year's value by the number of real entries for that year: Bloomington's 2018 chart shows 142 for two identical entries, which loads as 71. All-zero placeholder entries add an amount no public page shows, so a year with placeholders, with entries that differ, or with a value that doesn't divide evenly keeps its best estimate and is listed as approximate. A year no chart covers loads with no participant count, and the models leave that count out.

### Weather

Each circle's settings name its weather stations, river gauges, and lakes, and `cbc-forecast init` picks them near the circle. Bloomington's are below.

- **Count day and the two weeks before:** hourly airport observations (ASOS) from Minneapolis-St. Paul, with Flying Cloud filling an hour MSP missed, from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) (IEM). A day needs at least 20 hourly readings to get a low, high, or mean wind. Freezing degree-days are the sum over the 14 days before the count of max(0, 32 °F minus the day's mean temperature).
- **Snow depth and precipitation:** IEM's daily climate record for the Minneapolis-St. Paul area, which covers every count season. A trace loads as 0.0001, as IEM reports it.
- **Weather detail:** the same hourly reports also carry wind direction, gusts, and present-weather codes (such as `-SN BR` for light snow and mist): direction and present weather for every count, gusts from 1967 on. Before that, the strongest wind is the sustained wind. See [Weather one input at a time](#weather-one-input-at-a-time).
- **Weather the counters recorded:** the Audubon download's weather report, and for the MOU's counts the weather summary in its published results, give temperature, wind, snow, ice, cloud, and precipitation as the counters saw them. The MOU's codes change style across years, so one mapping file turns each code into one stored value, and an unknown code stops the load. Placeholder rows of zeros and blanks are dropped. The pooled fit learns from this record, and the forecast stands in for it (see [Forecasting from the pooled fit](#forecasting-from-the-pooled-fit)). Its still and moving water levels train the water ice estimate there.
- **Before a count:** the [National Weather Service](https://www.weather.gov/documentation/services-web-api) hourly forecast for the circle center supplies the count day's low, high, mean wind, and precipitation, and fills the freezing degree-day days not yet observed. For hours past the end of the NWS forecast, about a week out, the [Open-Meteo](https://open-meteo.com) 16-day forecast for the center fills in, so the forecast can run about two weeks before the count. A count day the NWS forecast doesn't fully reach takes all its forecast hours from Open-Meteo. On count day itself, the low, high, and mean wind use the hours already observed at the airport and the forecast for the rest. Snow depth is the latest observed depth before count day plus forecast snowfall to count day, with no settling or melt, so it's rough.
- **Temperature before every count in the region:** the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/iemre/)'s daily reanalysis (IEMRE) at each circle's center, the daily high and low over the 28 days before the count, for the water ice estimate under [Forecasting from the pooled fit](#forecasting-from-the-pooled-fit). A forecast reads the same for the days IEMRE has analyzed, usually through yesterday, and the airport's observed hours and the forecast for the rest.

### Other measures

Five more measures were loaded to test as inputs:

- **Snow depth up north:** daily depth at Duluth, Grand Rapids, and International Falls from IEM, averaged over the stations with a reading.
- **Lake ice:** ice-in and ice-out dates from the [Minnesota DNR](https://www.dnr.state.mn.us/ice_in/index.html) State Climatology Office for 9 Twin Cities lakes within 20 km of the circle center with at least 25 ice-in reports. A lake is frozen on a date when its latest report that winter on or before the date is an ice-in. The measure is the share of lakes frozen, leaving out a lake with no ice-in reported that winter.
- **River discharge:** daily mean discharge from U.S. Geological Survey gauges on the Minnesota River near Jordan and the Mississippi River at St. Paul, as log10 of ft³/s. Water temperature was loaded too, but neither gauge has measured it since 1999, so it covers only 11 and 12 counts and isn't tested.
- **Regional lake ice:** the share of lakes frozen, by the same DNR source and rule as the local lakes, over 16 lakes across central and northern Minnesota: every lake in DNR's ice-in list at or north of 45.5° N, from St. Cloud north, with an ice-in reported in at least 40 of the 59 winters from 1967 to 2025. The local lakes say how much nearby water froze. These say whether the region froze around the circle while its rivers stayed open.
- **Upstream river ice:** the share of 6 USGS gauges upstream of the circle whose daily discharge for the day is marked as affected by ice: the Minnesota River near Jordan, at Mankato, and at Montevideo, the Mississippi River at Aitkin, the Crow River at Rockford, and the Rum River near St. Francis. USGS's daily values carry no ice code; they mark a winter value `ESTIMATED` when ice affects the gauge. These gauges mark such days from the 1991 winter on, and only once a value is approved. So a reading before a gauge's first marked day, or one still provisional, is left out, and the measure covers only counts from 1991.

Each measure is taken from the day before the count, so it's known before count day.

### Effort on count day

A CBC measures birds found, so how hard and how the counters looked changes what a count finds as much as the birds do. For a circle loaded from an Audubon download, each count's effort comes from the download's two effort reports, and six measures are tested as inputs on top of participants. Each is tested only for the species groups it could plausibly reach, and each states its expected direction here, before its test ran:

| Measure | From | Tested for | Expected direction |
|---|---|---|---|
| Party hours | the sum of `hours` over each way parties traveled | every group | More hours, higher chances and numbers. Participants already carry most of it, so the added effect should be small. |
| Miles on foot | the sum of `distance` over the `foot` rows, kilometers turned into miles | every group | More miles, higher chances and numbers, most for small land birds found by walking: ground feeders, woodpeckers, and other. |
| Miles by car | the same over the `car` rows | every group | More miles, higher chances and numbers, most for birds seen from a road: raptors, waterfowl, and gulls. |
| Feeder hours | `feeder_hrs` | ground feeders, finches and irruptives, woodpeckers | More hours, higher chances and numbers. |
| Owling hours | `nocturnal_hrs` | owls | More hours, higher owl chances and numbers. |
| Owling miles | `nocturnal_distance`, taken as miles | owls | The same. |

Each also runs in the group total tests for the same groups, and the species total check covers whatever is added. More effort of any kind should raise the expected species total.

A count with travel rows but none for a way of travel has 0 miles for it. A travel row whose unit is neither miles nor kilometers leaves that way's miles unknown for the count, as does a count with no travel rows. Feeder and owling hours of 0 load as 0, since the report gives 0, not a blank, so a count that did no owling can't be told from one that didn't record it. Summary rows for one count that disagree on a value, or give a negative one, leave it unknown, and so does a negative distance.

Bloomington has 59 counts from the download. Party hours, foot miles, and car miles are known for 58 of them, feeder hours for all 59, and owling hours for 58, but only 3 counts record any owling. So the owl tests have almost nothing to work with, and a fail there says little.

## The models

### Inputs

Both models take only what's known before count day, so the forecast feeds them the same way as any past year:

- the count day's low and high temperature, mean wind, precipitation, and snow depth
- freezing degree-days over the 14 days before
- the number of participants
- the count year
- the species' own history over the 10 counts before: its found rate for the chance model, its mean log(number + 1) for the number model

Inputs are standardized. The 10-count history is there because the species total rose from the 40s in the 1970s and 1980s to the 60s around 2000 and has fallen since, which a straight-line year trend can't follow. The first count (1967) has no history, so it's never fitted or scored.

For the forecast, participants are the mean of the last 5 counts unless the compiler passes a better number.

A candidate measure added to a species' version (see [Which measures beat chance](#which-measures-beat-chance)) is held to the range it took on the fitted counts: a value past either end takes that end, for chances and numbers, in the forecast and in each held-out year, where the range is the other years'. A found-only fit takes the same range as the fit over every count, the range of every fitted count, not only of the counts that found the species. A linear fit's slope says nothing past the counts it was fitted on. On December 11, 2026, DNR's reports read every regional lake open, a share of 0, while the fitted counts ran from 0.5 to 1. Carrying the slope on to 0 put American Wigeon at 13.5 birds over every count; held at 0.5, it reads 2.7. The local lakes share also read 0, which the fitted counts reach, so Snow Bunting's number doesn't change.

### Found or not

For each species found in at least 5 years and missed in at least 5 (75 species), a logistic regression with an L2 penalty at C = 0.1. Species found nearly every year (22) or in fewer than 5 years (47) get their found rate as their chance. A species counts as found when it was seen on count day: count-week birds don't count.

The expected species total is the sum of the chances.

### How many

For each species seen on count day on at least 10 counts (80 species, including the 22 found nearly every year), a ridge regression on log(number + 1), with strength 10. Count-week birds and species not reported count as 0. The log scale keeps a flock of 2,000 compared with 1,000 the same step as 20 compared with 10, so a few huge flocks don't decide the fit.

The number shown is exp(prediction) − 1, which sits closer to a median than a mean. The mean of a flocking species is pulled up by its rare huge flocks, so it would rarely be the number counters see. A negative binomial count model was the other choice. It needs a dispersion per species from about 58 counts and an iterative fit inside every shuffle in the tests below, and the log scale already keeps flocks from dominating.

That fit counts a miss as 0, so a species found on half the counts gets a typical number under 1 even when the counts that find it see several: American Kestrel read "0 (0 to 2)" at a 48% chance. The forecast shows the number when found instead. Each species' picked version is fitted again on only the counts that found it, with the same inputs and added measure, and its exp(prediction) − 1, at least 1, is shown as "when found". A species whose number comes from the pooled fit takes its number when found from the pooled fit refitted on found counts only, fed the same forecast weather and stand-ins. The number when found is never below the number over every count: that one averages in the misses as 0, so where a found-only fit falls below it, the forecast raises it to that number. The number over every count stays in the JSON, since turnout's extra birds add those up with the misses as 0. [The number when found](#the-number-when-found) gives how this way was picked.

### Ranges

- **A species' number:** the prediction plus the 10th and 90th percentiles of that species' own held-out errors, turned back into birds.
- **A species' number when found:** the same, from the held-out errors on the years that found the species, of the found-only prediction raised as the forecast raises it.
- **The species total:** the expected total plus the 10th and 90th percentiles of how far each held-out year's actual total landed from its prediction. The first try treated each species as an independent coin flip (a Poisson-binomial range), and the actual total landed inside that 80% range in only 40% of years. Species aren't independent: a good year is good for many at once. So the forecast uses the held-out errors instead.

## Validation

### Leave one year out

Each year is held out in turn: the model is fitted on every other year, then predicts the held-out year. Every score below is on held-out years only.

Each model has to beat two things:

- **History:** a species' found rate, mean log(number + 1), or the mean species total over the 10 counts before the held-out year (fewer near the start).
- **The model without weather:** participants, count year, and the species' recent history only, fitted on the same years. This is what tells whether weather adds anything.

Chances are scored by the Brier score (the mean squared difference between the chance and 1 or 0; lower is better). Numbers are scored by the mean squared error of log(number + 1). The species total is scored by mean absolute error.

C = 0.1 for the chance model was picked from 0.03, 0.1, 0.3, and 1, and ridge strength 10 from 1, 3, 10, 30, and 100, by this same validation. So the scores run a little optimistic.

### Which measures beat chance

Picking inputs species by species doesn't work here. Added one at a time, each candidate measure helped about a quarter of the species and hurt three quarters. Weather, which makes the predictions worse overall, also helped 23 of 75 species. That's what an input with no real effect does with this many species and this few years. So inputs are tested by species group, with 8 groups from [`species_groups.csv`](../src/cbc_forecast/model/species_groups.csv): waterfowl, gulls, ground feeders, finches and irruptives, owls, raptors, woodpeckers, and other.

For each group and measure:

1. **Real change:** the group's mean held-out score with the measure, minus without. Below 0 is better.
2. **Shuffles:** the same change with the measure's values shuffled among the count years in the same 10-year block (1967 to 1976, 1977 to 1986, and so on, to 2017 to 2025), everything else kept. Each family of tests gets enough shuffles, in steps of 1,000, that a test no shuffle beats can pass its correction alone: 999 for up to 50 tests, 1,999 for up to 100. A shuffled measure keeps its slow rise or fall across the decades but loses its year-to-year swings. A measure that only follows the long-term trend does about as well shuffled as real, and can't pass. Weather's six inputs are shuffled together as one block.
3. **p-value:** the share of shuffles whose change is at or below the real one, counting the real run as one of the shuffles: 1 / (1 + shuffles) when no shuffle beats it, 0.001 at 999 shuffles.
4. **False discovery rate:** 8 groups times weather and 4 candidates is 40 tests, and at p ≤ 0.05 about 2 would pass by chance alone. Each p-value is adjusted by the Benjamini-Hochberg method over all 40, which holds the expected share of false passes among the passes to about 5%.
5. **Rule:** the group uses the measure when the real change is below 0 and the adjusted p-value is 0.05 or less. Requiring both matters, since a shuffled input usually hurts, so beating the shuffles alone could pass a measure that still makes the group worse.

Weather is tested first. Each candidate is then added to the group's version: with weather where weather passed, else without. Weather's pass is decided before the candidate tests, counting each of them as p = 1, so a weather pass also passes the full correction. When more than one candidate passes for a group, the one with the lowest real change is added. Numbers run the same tests on their own, so a group can take weather for its numbers and not for its chances.

Group totals (all individuals of a group's species) get the same model and tests on log(1 + total): weather, freezing degree-days alone, and each candidate, each added to the version without weather. That's 8 groups times 6 measures, 48 tests, corrected as their own family. They feed the forecast's weather discussion, not the species numbers.

Each measure's shuffles come from a seed set by its name, so a rerun on the same data gives the same answer.

The first version of these tests shuffled across all years, with 200 shuffles and no correction. 4 of 32 pairs passed, where chance gives about 2. Shuffling within decades and correcting for 40 tests cut that to 1. Snow up north is where the difference showed: owls and waterfowl beat 97% of shuffles across all years, but 86% and 94% inside decades, so much of what it seemed to add was the long-term trend.

### Regional freeze-up, stated before the tests

Counters find more Bald Eagles, they say, when water across the region has frozen and the circle's rivers are some of the last open water. The two regional measures test that, and they're tested only for the groups that idea is about: raptors, waterfowl, and gulls. That's 6 tests added to each family above, corrected with the rest.

Expected directions, written down before any of these tests was run:

- **Raptors:** more birds found after a wider freeze-up, by either regional measure. Eagles that feed on fish and waterfowl gather where water stays open.
- **Waterfowl:** more birds found after a wider freeze-up, by either measure. Ducks pushed off frozen lakes to the north gather on the open rivers.
- **Gulls:** fewer birds found after a wider freeze-up, by either measure. After cold spells gull numbers fall (below), so gulls likely leave the region instead of gathering.

The group tests score whether a measure makes held-out predictions better, not which way it moves the numbers, so the direction is checked afterward from the fitted effect: for each species in the group with a number model, the same fit as the species tests below, unshuffled, averaged over the group.

Two species get a single test each, with its direction stated here first. For each, a least-squares fit of log(number found + 1) on the count year, participants, and the measure, over the counts with complete weather and all three. The statistic is the measure's coefficient. The p-value is one-sided in the stated direction: the share of 999 shuffles (the count for a family of 3) of the measure within the same 10-year blocks whose coefficient is at or beyond the real one, counting the real run. The three tests are adjusted together by Holm's method, and one passes when its effect goes the stated way and its adjusted p-value is 0.05 or less.

- **Bald Eagle and regional lake ice:** after allowing for the long-term rise and turnout, more eagles are found on counts after a wider regional freeze-up.
- **Common Goldeneye and regional lake ice:** after allowing for the trend and turnout, more goldeneyes are found on counts after a wider regional freeze-up.
- **Common Goldeneye and freezing degree-days:** after allowing for the trend and turnout, more goldeneyes are found on counts after more freezing degree-days.

Regional lake ice stands for "a wider freeze-up" in the species tests because it covers nearly every count, and the upstream river ice covers only counts from 1991.

### Weather one input at a time

Weather is tested as one block of six inputs, and one input that matters can hide in a block where the other five add noise. So wind is also tested alone, with seven more weather details from the hourly airport reports:

| Measure | What it is |
|---|---|
| Mean wind, tested alone | The count day's mean wind, the same value the weather block uses |
| Count hours with snow | The share of reports from 7 AM to 5 PM with snow falling (`SN`, `SG`, `SHSN`); blowing snow alone doesn't count |
| Count hours with rain | The same share for rain or drizzle (`RA`, `DZ`, `SHRA`) that isn't freezing |
| Count hours with freezing rain | The same share for freezing rain or drizzle (`FZRA`, `FZDZ`) |
| Count hours with fog | The same share for fog in any form (`FG`, `FZFG`); mist (`BR`) and fog in the vicinity don't count |
| Strongest wind or gust | The highest gust in count hours, or sustained wind where it's higher; a report with no gust had none to report |
| Lowest wind chill | The lowest wind chill in count hours, by the NWS formula, which applies at 50 °F and below with 3 mph of wind or more |
| Wind from the north, 3 days before | The mean wind component from the north over the 3 days before the count, in mph; a south wind is negative |

Count hours are 7 AM to 5 PM local time, when count parties are out. A count-hour measure needs 8 of those 10 hourly reports, and the wind from the north needs 60 of the 72 hours before. Each measure comes from the first hourly station with enough reports, as for the weather block.

Each measure is added alone to the version without weather, for every group, and tested by the same within-decade shuffles. These tests are corrected as their own family, 8 groups times 8 measures, 64 tests, so adding them leaves the weather and candidate tests as they were. With 64 tests a lone pass needs a p-value under 0.05 / 64, so by the shuffle rule above the family gets 1,999 shuffles. A measure that passes for a group is added like a candidate, except to a group that already takes weather, since it was tested on top of the version without.

The effect each measure is expected to have, set down before the tests ran. A CBC measures birds found, so each one is about what counters find, not how many birds are around:

| Measure | Expected effect |
|---|---|
| Mean wind | Stronger wind means fewer small birds found (ground feeders, finches and irruptives, woodpeckers, and other) and lower numbers of them: they keep to cover, and counters hear fewer calls |
| Snow | More hours of snow means fewer small birds found and lower numbers |
| Rain | More hours of rain means fewer small birds found and lower numbers |
| Freezing rain | More hours of freezing rain means fewer small birds found and lower numbers |
| Fog | More hours of fog means fewer waterfowl and gulls found and lower numbers, since birds out on open water can't be seen |
| Strongest wind or gust | Stronger gusts mean fewer small birds found and lower numbers |
| Lowest wind chill | A colder wind chill means fewer small birds found and lower numbers |
| Wind from the north | A stronger north wind before the count means more finches and irruptives, owls, and raptors found, and fewer waterfowl |

A test's real change shows whether the measure helps the predictions, not which way it pushes them. The direction comes from the measure's coefficient when it's added alone to the version without weather and fitted to every count, in [`weather_detail.json`](../results/weather_detail.json).

## Results

### Found or not

[`validation.json`](../results/validation.json), [`measure_tests.csv`](../results/measure_tests.csv), [`candidates.json`](../results/candidates.json):

| | Model | Without weather | History |
|---|---|---|---|
| 75 modeled species, mean Brier score | 0.149 | 0.146 | 0.156 |
| Species total, mean absolute error | 6.7 | 6.7 | 6.3 |

- Weather doesn't improve the chances. The model beats history for 48 of 75 species, but the version without weather does slightly better still, so that gain comes from participants, the year, and recent found rates.
- Weather passes for no group. Gulls come closest: weather lowers their mean Brier score by 0.0027 and beats 96% of shuffles (p = 0.042), but adjusted for 40 tests that's 0.45.
- One candidate passes: the share of lakes frozen for ground feeders (13 species), real change −0.0056, no shuffle beat it, adjusted p = 0.040. It's not a group open water should matter to. It may stand in for the cold and snow that bring them to feeders. One pass is a lead to check, not a finding.
- With lake ice added for ground feeders, the mean Brier score goes from 0.146 to 0.145, and the species total's mean error from 6.70 to 6.65.
- For the species total, neither model beats history. The year-to-year swing is shared across species, and per-species chances don't capture it. The forecast shows the 10-count average next to its total, with each one's mean error, for that reason.

### How many

[`numbers.json`](../results/numbers.json), [`numbers.csv`](../results/numbers.csv), [`number_tests.csv`](../results/number_tests.csv), [`group_total_tests.csv`](../results/group_total_tests.csv):

| 80 species, mean squared error of log(number + 1) | |
|---|---|
| History | 0.855 |
| Model without weather | 0.738 |
| Model with weather for every species | 0.737 |
| Versions the tests pick | 0.701 |

The tests that pass. A group with two passing candidates takes the one with the lower real change:

| Tested on | Measure | Group | Species | Real change | Median shuffled change | p-value | Adjusted p-value |
|---|---|---|---|---|---|---|---|
| Species numbers | Weather | gulls | 4 | −0.470 | +0.187 | 0.001 | 0.040 |
| Species numbers | Share of lakes frozen | ground feeders | 17 | −0.017 | +0.011 | 0.002 | 0.040 |
| Species numbers | Share of lakes frozen | gulls | 4 | −0.121 | +0.065 | 0.007 | 0.047 |
| Species numbers | Snow depth up north | owls | 4 | −0.012 | +0.003 | 0.004 | 0.047 |
| Species numbers | Snow depth up north | waterfowl | 18 | −0.017 | +0.011 | 0.007 | 0.047 |
| Species numbers | Share of lakes frozen | waterfowl | 18 | −0.015 | +0.019 | 0.007 | 0.047 |
| Group total | Weather | gulls | | −1.202 | +0.410 | 0.002 | 0.032 |
| Group total | Freezing degree-days | gulls | | −1.515 | +0.106 | 0.001 | 0.024 |
| Group total | Share of lakes frozen | gulls | | −0.424 | +0.125 | 0.001 | 0.024 |

- 71 of 80 species do better than history with the versions the tests pick. Most of that is participants, the year, and recent numbers.
- Weather moves gull numbers a lot, unlike gull chances, and freezing degree-days alone carry it for the gull total. The direction is the reverse of gulls crowding onto open water. Gull totals rose sharply from 1992 to 2012 (a median of 712 a count, compared with 2 before 1992) and fell after (24 from 2013), and 10 of the 20 mildest counts fall in 1992 to 2012, so a plain split by third mixes the decades in. Compared with each count's own 10 counts before, as the model's recent history takes them, the median ratio of a count's gull total to its own recent average is 0.83 on the mildest third of counts by freezing degree-days, 0.71 on the middle third, and 0.04 on the coldest. The ratio still carries a sudden rise or drop into the 10 counts after it, so leaving out 1992 to 2001 and 2013 to 2022, the coldest third is 0.02 times, compared with 0.71 for the other counts, and the mildest 0.57, compared with 0.08. After a cold stretch, gulls leave.
- Waterfowl numbers don't follow weather (weather makes them worse, +0.013). Snow up north passes for them and is added. Lake ice passes too, by a little less (−0.015), so it isn't added. The waterfowl total passes nothing; lake ice comes closest (adjusted 0.056).
- Lake ice for ground feeder numbers and snow up north for owl numbers are leads to check, like lake ice for ground feeder chances.
- Neither river's discharge passes for anything.
- The 80% number range holds the actual number in 77% of held-out years, checked by leaving each year's own error out of the percentiles. A little short of 80%.

### Effort on count day, tested

These tests ran on the Audubon load of Bloomington: 59 counts from the download plus the 2025 count from the MOU's published results, 60 counts in all, 59 of them scored. The effort values come from the download, so the 2025 count has none and takes the fitted mean, as any count missing a value does. Party hours, foot miles, car miles, owling hours, and owling miles are known for 58 counts, and feeder hours for 59. With the effort measures added, the chance and number families each have 69 tests: weather for 8 groups, the 4 earlier candidates for 8 groups, party hours, foot miles, and car miles for 8 groups, feeder hours for 3, and owling hours and miles for 1 each. The group total family has 77. The MOU load's numbers above aren't changed by this; a refit on the Audubon load gives somewhat different ones.

The result, compared with each expectation stated under [Effort on count day](#effort-on-count-day) above. The numbers are from the current fit, with the regional freeze-up tests in each family (75 tests for chances and for species numbers, 83 for group totals) and 1,999 shuffles each (see [Shuffles sized to each family, tested](#shuffles-sized-to-each-family-tested)):

- **Chances.** No effort measure passes for any group. The closest is party hours for gulls (4 species): real change −0.0124, p = 0.007, but 0.200 adjusted. Car miles for gulls (adjusted 0.263) and raptors (0.366) come next. Feeder hours don't help the feeder groups' chances (ground feeders adjusted 0.484, the other two worse with them), and neither owling measure helps owls (adjusted 0.738 and 0.658).
- **Species numbers.** No effort measure passes. Car miles come closest, for gulls, raptors, and waterfowl, each at adjusted 0.101, with real changes of −0.262, −0.004, and −0.026, then for finches and irruptives (0.103). Foot miles come as close only for waterfowl (adjusted 0.101), not the land birds the expectation named. Feeder hours for ground feeders go the expected way (−0.0078, adjusted 0.103), but make finch and woodpecker numbers worse. Party hours for finches and irruptives and for waterfowl are next (0.115 and 0.131). These are the groups the car expectation named, and party hours point the same way, but none clears the cutoff. Owling hours for owls reach adjusted 0.220.
- **Group totals.** Two effort tests pass: party hours for the woodpecker total (real change −0.0064, p = 0.002, adjusted 0.021) and car miles for the owl total (−0.0155, p = 0.003, adjusted 0.028). Both go the expected way: in a least-squares fit of log(1 + total) on participants, year, and the measure over the 58 counts with a value, one standard deviation more party hours goes with a woodpecker total about 13% higher, and one more of car miles with an owl total about 24% higher. Car miles for owls isn't the measure the expectations named for owls, and party hours for woodpeckers is a small effect; both are leads to check, not findings.
- **Species total.** No effort measure was added to any species' chances. Lake ice for ground feeders now is, which moves the species total's held-out mean error from 6.66 to 6.61.

So on this circle, effort beyond turnout doesn't measurably change which species a count finds. Participants already carry much of it: across the counts, participants correlate with party hours at 0.65, foot miles at 0.76, and car miles at 0.57, and once participants are in the model, the extra effort changes the held-out scores by amounts the shuffles match. What it may change is how many birds a count finds of the birds seen from roads, which is where the near misses fall. Owling has the least to show, with only 3 of 58 counts recording any.

> CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere.

### Regional freeze-up, tested

[`regional_freeze.json`](../results/regional_freeze.json). These tests ran on the same Audubon load as the effort tests: 60 counts, 59 of them scored. Regional lake ice has a value on all 60. Upstream river ice has one on 35, the counts from 1991 on, so its tests rest on those 35 and the rest take the fitted mean. Each family is corrected over every test in it, the effort tests included: 75 for chances, 75 for species numbers, 83 for group totals, with 1,999 shuffles each.

The group tests, compared with each direction stated under [Regional freeze-up, stated before the tests](#regional-freeze-up-stated-before-the-tests):

- **Chances.** Neither measure passes for any group. The closest is regional lake ice for waterfowl (21 species): p = 0.027, 0.366 adjusted.
- **Species numbers.** Regional lake ice passes for waterfowl (18 species): real change −0.035 compared with a shuffled median of +0.014, p = 0.0005 (no shuffle beat it), adjusted 0.012. Gull numbers now take weather, so regional lake ice is tested on top of it for gulls (4 species), and there it doesn't pass: −0.143 compared with +0.042, p = 0.008, adjusted 0.075. Weather carries most of what it added for gulls. It doesn't pass for raptors (11 species, adjusted 0.373). Upstream river ice passes for nothing; waterfowl come closest (p = 0.021, adjusted 0.103), and for gulls, on top of weather, it adds almost nothing (−0.0006, adjusted 0.295).
- **Group totals.** Regional lake ice passes for the gull total (real change −0.691, p = 0.0005, adjusted 0.021) and the waterfowl total (−0.089, p = 0.002, adjusted 0.021), not the raptor total (adjusted 0.993). Upstream river ice passes for no total.
- **Direction.** Gulls go the stated way: after a wider regional freeze-up, fewer gulls are found (mean effect −0.475 in log(number + 1) per standard deviation of regional lake ice; 1 of 4 species rises). Waterfowl go the other way: fewer are found, not more (−0.222; 3 of 18 species rise). Raptors show no clear direction (−0.049; 2 of 11 rise), and their tests don't pass. Upstream river ice leans the same way for gulls (−0.247) and waterfowl (−0.127), and is flat for raptors (−0.001).

Regional lake ice is added to the number model of the 18 waterfowl species, the same way the other measures are. A forecast uses it with the latest ice-in reports before the count.

The stated single-species tests, on 60 counts, Holm-adjusted over the three:

| Species | Measure | Expected | Counts found | Effect per SD | p-value | Adjusted | Passes |
|---|---|---|---|---|---|---|---|
| Bald Eagle | Regional lake ice | more | 46 of 60 | −0.006 | 0.590 | 1.0 | no |
| Common Goldeneye | Regional lake ice | more | 51 of 60 | +0.145 | 0.337 | 1.0 | no |
| Common Goldeneye | Freezing degree-days | more | 51 of 60 | +0.033 | 0.537 | 1.0 | no |

The effect is the change in log(number found + 1) for one standard deviation more of the measure, after the count year and participants. None passes. More Bald Eagles are not found after a wider regional freeze-up on this circle; the fitted effect is near zero and on the other side. Goldeneyes lean the expected way for both measures (about 16% more in number + 1 per standard deviation of regional lake ice), but no more than shuffled years do.

So a wider freeze-up across the region does change how many water birds this circle finds, but the other way from the open-water idea for waterfowl: both ducks and gulls are found in smaller numbers after the region freezes, as if fewer stay on the circle's rivers to be found. The eagle story isn't borne out.

> CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere.

### Shuffles sized to each family, tested

With 999 shuffles, the smallest p-value is 0.001, and Benjamini-Hochberg over m tests lets a lone test pass only at 0.05 / m or under, so in a family of more than 50 tests no single strong effect could pass on its own. On the Audubon load the chance and species number families hold 75 tests and the group total family 83, so each now runs 1,999 shuffles, by the rule under [Which measures beat chance](#which-measures-beat-chance). The weather detail families already ran 1,999, and the three stated single-species tests keep 999; neither changes.

These come from the same Audubon load as the two sections above: 60 counts, 59 of them scored. Every test was rerun on the same data with 999 and with 1,999 shuffles. Each test whose pass changed:

| Tested on | Measure | Group | Species | Real change | Adjusted p, 999 shuffles | Adjusted p, 1,999 shuffles | Now |
|---|---|---|---|---|---|---|---|
| Chances | Share of lakes frozen | ground feeders | 14 | −0.0052 | 0.075 | 0.037 | passes |
| Species numbers | Weather | gulls | 4 | −0.462 | 0.012, not passed | 0.012 | passes |
| Species numbers | Regional lake ice | gulls | 4 | −0.407, then −0.143 | 0.012 | 0.075 | fails |
| Species numbers | Snow depth up north | gulls | 4 | −0.271, then +0.017 | 0.012 | 0.462 | fails |

- **Lake ice for ground feeder chances** passes now. No shuffle beat it at 999, but 0.001 × 75 is above 0.05. It's the same lead the MOU load showed, not a group open water should matter to. With it added, the mean Brier score goes from 0.1437 to 0.1428 and the species total's mean error from 6.66 to 6.61, over the 59 scored counts. Lake ice has a value on 57 of the 60.
- **Weather for gull numbers** passes now. It had an adjusted p-value of 0.012 before, but weather is decided first with every candidate test counted as p = 1, and at 999 shuffles that is 0.001 × 75 = 0.075. At 1,999 it clears. Gull numbers take weather, as they do on the MOU load.
- **Regional lake ice and snow up north for gull numbers** stop passing. They aren't weaker by the shuffles: they are now tested on top of weather, and weather already carries most of what they added. Regional lake ice's real change goes from −0.407 to −0.143, snow up north's from −0.271 to +0.017. Lake ice for gulls still passes on top of weather (−0.118, adjusted 0.012), so gulls take weather plus lake ice, and regional lake ice goes only to the 18 waterfowl.
- **Group totals.** No pass changes. Of the 10 passing tests, 6 have lower adjusted p-values, for example lake ice for the waterfowl total from 0.050 to 0.029, and 4 stay at 0.021.

Every other test keeps its result. With these, the species number versions the tests pick have a held-out mean squared error of 0.702, from 0.711, and 72 of 80 species beat history, from 73.

The fit took 2 hours 10 minutes locally, compared with 1 hour 40 minutes for the same fit at 999 shuffles, both run side by side on one machine.

> CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere.

### Weather one input at a time

[`weather_detail.json`](../results/weather_detail.json), [`weather_detail_tests.csv`](../results/weather_detail_tests.csv), [`weather_detail_number_tests.csv`](../results/weather_detail_number_tests.csv):

These come from a fit on Bloomington's Audubon CBC data, with the 2025 count added from the MOU's published CBC results: 60 counts (1945, then 1967 to 2025), 59 of them scored, since the first has no counts before it. Every detail has a value on all 60. Snow fell in count hours on 27 counts, fog on 12, rain on 7, and freezing rain on 4.

CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere. The 2025 count is from the MOU's published CBC results ([Minnesota Ornithologists' Union](https://moumn.org/CBC/)), as a supplement.

No detail passes for any group, on chances or on numbers. Each family is 64 tests with 1,999 shuffles. Wind tested alone, outside the weather block, doesn't pass either, so the block isn't hiding a wind effect large enough for 59 counts to show.

The closest are the lowest wind chill for waterfowl and gull numbers:

| Tested on | Measure | Group | Species | Real change | Median shuffled change | p-value | Adjusted p-value |
|---|---|---|---|---|---|---|---|
| Species numbers | Lowest wind chill | waterfowl | 18 | −0.014 | +0.014 | 0.001 | 0.064 |
| Species numbers | Lowest wind chill | gulls | 4 | −0.202 | +0.053 | 0.003 | 0.096 |

Both point the same way: a warmer wind chill, more counted (15 of 18 waterfowl and all 4 gulls have a positive coefficient). That matches the lower gull numbers found on counts after a cold stretch, which freezing degree-days already show, seen here through count-day cold.

Compared with the expected effects, with the direction from each detail's coefficient fitted to every count:

| Measure | Expected | Found |
|---|---|---|
| Mean wind | Fewer small birds | As expected: lower chances and numbers for all four small-bird groups (ground feeders, finches and irruptives, woodpeckers, other). Closest test: woodpecker numbers, p = 0.038, adjusted 0.42 |
| Snow | Fewer small birds | Mostly as expected: lower for ground feeders, woodpeckers, and other; finches and irruptives a little higher |
| Rain | Fewer small birds | Mixed: lower chances for finches and other, higher for woodpeckers, near 0 for ground feeders. 7 counts had rain |
| Freezing rain | Fewer small birds | Lower chances for all four small-bird groups. 4 counts had it, too few to read much into |
| Fog | Fewer waterfowl and gulls | As expected: lower chances for 16 of 21 waterfowl and all 4 gulls |
| Strongest wind or gust | Fewer small birds | As expected: lower chances and numbers for all four small-bird groups |
| Lowest wind chill | Colder means fewer small birds | Mostly as expected: a warmer wind chill raises chances for ground feeders, woodpeckers, and other; finches and irruptives the reverse |
| Wind from the north | More finches, owls, and raptors; fewer waterfowl | Not as expected: lower chances for finches and irruptives (6 of 8 species) and raptors (7 of 10), near 0 for owls; waterfowl a little lower, as expected |

Most details lean the expected way, but none by enough to beat the shuffles. With 59 counts, the tests catch only large group effects, so a fail here doesn't show the weather has no effect on what counters find.

### Freezing degree-days as a stand-in for ice

- Compared with the ice the counters recorded ([`freeze_by_lake_ice.csv`](../results/freeze_by_lake_ice.csv)), freezing degree-days only roughly track it. Open water shows up as a low value, but partly open, partly frozen, and frozen counts all averaged 160 to 175, so the frozen levels overlap too much to read ice from it.
- Compared with DNR's ice-in dates ([`freeze_by_dnr_lake_ice.csv`](../results/freeze_by_dnr_lake_ice.csv)), they do much better: a count with the lake frozen had more freezing degree-days than one with it open 96% of the time. But of 304 lake and count pairs, only 26 were open, from 8 count years, so the open side rests on few counts.

### Weather learned from nearby circles

[`pooled_fit.json`](../results/pooled_fit.json), from `cbc-forecast pooled-fit` (see the [README](../README.md#learn-weather-from-nearby-circles)).

About 50 counts can't separate a real weather effect from noise, which is why weather makes Bloomington's chances worse above. Every other circle in the Audubon download has count-day weather and effort too. So this fit learns the weather and effort effects from many circles, then fits Bloomington leaning on them, and scores that on Bloomington's held-out counts. When it still wins fed what a forecast can know, the forecast uses it (see [Forecasting from the pooled fit](#forecasting-from-the-pooled-fit)).

**Circles and counts.** Every circle in Minnesota, Wisconsin, and Iowa with at least 10 fitted counts: 187 circles and 6,557 counts from 1950 to 2024 (62 circles and 2,104 counts in Minnesota, 87 and 3,202 in Wisconsin, 38 and 1,251 in Iowa). A count is fitted when the download gives its field counters, low and high temperature, strongest wind, and snow depth, and the circle has a count before it. 29 counts in 13 circles are left out because each lists the same reported name twice with different numbers, which can't be added up safely. The rest of those circles stay in. The count goes whole, since dropping only that species would read as not found. Each species is fitted on the circles that found it in the years kept, a median of 129 circles and 4,930 counts for chances, and 170 circles and about 6,190 counts for numbers. Bloomington is scored on 50 of its 59 counts in the download, 1967 to 2024: 8 have no weather row, and the first has no count before it. So it scores 71 chance species and 72 number species, compared with 75 and 80 on the 58 counts above.

**Inputs.** Everything comes from the download; no other weather or other measure is loaded for any circle:

- weather the counters recorded: low and high temperature, strongest wind, snow depth, how frozen still water and moving water were (open, partly open, partly frozen, frozen), the heaviest snow and the heaviest rain falling (none, light, heavy), and fog
- effort: log(1 + party hours) on foot, by car, at feeders, and owling
- each circle's own baseline and its own effect of log(participants), since circles differ in habitat and in how turnout plays out
- the count year, and the circle's own 10-count history of the species, as in the models above
- for waterfowl and gulls, each weather input times the circle's open-water share (its share of counts with moving water open or partly open, which the download gives), so a circle with rivers that stay open can have its own freeze slope

A water, rain, snow-falling, fog, or effort-hours value a count lacks takes the mean of the fitted counts, as a candidate measure does.

**The fit.** Two steps per species and model, with the same penalties as the models above on standardized inputs (C = 0.1 for chances, ridge strength 10 for numbers):

1. The regional fit: logistic regression for found or not, ridge on log(number + 1), over every circle's counts, with one weather and effort effect shared by all.
2. Bloomington's fit: the same inputs on its own counts, with its weather and effort effects shrunk toward the regional ones instead of toward 0. Participants, year, and history shrink toward 0 as before.

Each count year is held out in turn from every circle, the regional fit is refit without it, and Bloomington's count in that year is predicted. Its history, the inputs' standardization, and the open-water shares leave that year out too.

**How strongly Bloomington leans on the region.** The strength of the pull toward the regional effects is picked for each held-out year without looking at that year. For held-out year Y, each strength in 1, 3, 10, 30, 100, and 300 is scored by a second leave-one-year-out over Bloomington's other 49 counts, each predicted with both it and Y left out, and Y is predicted with the strength that scored best. The regional effects with two years out are estimated from the one-year-out fits (each year's pull on them, added up), so Y still reaches the pick, but only through its second-order effect on the regional fit. The pick was the same in all 50 years: 100 for chances and 300 for numbers.

**Scores on the same 50 counts.** History, the version without weather (participants, year, and history), Bloomington alone with the download's weather and effort shrunk toward 0, and the pooled fit:

| | History | Without weather | Bloomington alone | Pooled, strength picked per year |
|---|---|---|---|---|
| 71 chance species, mean Brier score | 0.161 | 0.150 | 0.151 | 0.148 |
| 45 found on 5 to 25 counts, mean Brier score | 0.169 | 0.158 | 0.158 | 0.156 |
| 72 number species, mean squared error of log(number + 1) | 0.928 | 0.754 | 0.795 | 0.723 |

The pooled fit beats the version without weather on both: chances 0.148 vs. 0.150, numbers 0.723 vs. 0.754. Bloomington alone, with the same weather and effort inputs but no region to lean on, does worse than leaving them out (0.151 and 0.795), so the gain comes from the region, not from the download's weather fields.

For context, the pooled fit at each fixed strength. Picking one of these after seeing them would run optimistic, which is why the headline uses the per-year pick:

| Fixed strength | 1 | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|
| Chances, mean Brier score | 0.173 | 0.160 | 0.151 | 0.149 | 0.148 | 0.148 |
| Numbers, mean squared error | 0.944 | 0.875 | 0.799 | 0.749 | 0.727 | 0.723 |

At 10, the same strength as the other penalties, Bloomington's fit still follows its own counts and scores like Bloomington alone. The pull has to be strong before the region helps.

The current model's scores above are 0.149 with weather and 0.146 without for chances, and 0.738 without weather and 0.701 for the versions the tests pick for numbers. Those come from the MOU load with airport weather and the freeze before the count, on 58 counts and more species, so they don't compare one to one with these. The comparison that holds is with the version without weather on the same 50 counts.

- **By group.** With the strength picked per year, numbers improve for gulls (2.15 vs. 2.49), waterfowl (0.83 vs. 0.87), ground feeders (0.559 vs. 0.573), owls, woodpeckers, and the rest, and get slightly worse for raptors (0.253 vs. 0.250) and finches and irruptives (1.941 vs. 1.939). Chances improve most for gulls (0.154 vs. 0.160), the one group where weather came closest to passing above, and get slightly worse for finches and irruptives (0.158 vs. 0.157).
- **Borderline species.** The 45 species found on 5 to 25 counts gain about as much as the rest: 0.156 vs. 0.158.

So weather learned from 187 circles stops weather from hurting Bloomington's predictions, as long as Bloomington's own fit is held close to it. The gain over leaving weather out is small for chances and larger for numbers.

**Which regional effects are clear.** Each effect is per standard deviation of its input (14 °F for the low, 13 °F for the high, 7 mph of wind, 6 inches of snow, about one level of water ice), in log-odds of being found or in log(number + 1). An open-water effect is per standard deviation of its weather input and per unit of the circle's open-water share, measured from the mean share. Each standard error comes from refitting with each count year left out in turn (a jackknife), since all the circles counted in one year share its weather. An effect is clear when its Benjamini-Hochberg adjusted p-value over every effect in the model is at most 0.05: 1,148 effects for chances, 1,116 for numbers. Each effect describes what the counters found, not how many birds were there.

| Input | Chances: clear lower, clear higher (of 71) | Numbers: clear lower, clear higher (of 72) |
|---|---|---|
| Moving water frozen | 12, 0 | 12, 1 |
| Still water frozen | 5, 2 | 10, 7 |
| Snow depth | 8, 2 | 14, 6 |
| Strongest wind | 3, 0 | 20, 1 |
| Rain falling | 2, 0 | 13, 0 |
| Snow falling | 2, 0 | 8, 4 |
| Fog | 1, 0 | 6, 0 |
| High temperature | 1, 3 | 2, 9 |
| Low temperature | 0, 1 | 2, 2 |
| Party hours by car | 0, 37 | 0, 43 |
| Party hours on foot | 0, 27 | 0, 49 |
| Owling hours | 0, 16 | 0, 35 |
| Feeder hours | 1, 8 | 2, 19 |

- **Frozen water and water birds.** When moving water froze, fewer waterfowl and gulls were found: lower chances for 8 waterfowl, both common gulls, Great Blue Heron, and Eastern Screech-Owl, and lower numbers for 6 waterfowl and both gulls. Frozen still water lowers the numbers of 8 waterfowl and Ring-billed Gull too, and goes with more ground feeders and House Finches counted.
- **Snow depth.** Deep snow goes with fewer gulls, waterfowl, and open-country raptors (Northern Harrier, Rough-legged Hawk, American Kestrel, Merlin) found, and more Horned Larks, Snow Buntings, pheasants, doves, cardinals, and Blue Jays.
- **Wind and rain.** Wind lowers the numbers of 20 species, mostly small birds, woodpeckers, and owls, and the chances of finding 3 owls. Rain lowers the numbers of 13, mostly raptors, woodpeckers, and small birds.
- **Effort.** More party hours by car and on foot raise the chances and numbers of most species, after each circle's own participants effect. The tests on Bloomington alone found no effort measure beyond participants that passed for its chances or species numbers.
- **Open water.** Of 225 open-water effects for chances and 180 for numbers, 2 are clear, both for numbers: on circles with more open water, Canada Goose numbers drop more with snow depth, and Snow Goose numbers drop more when moving water freezes. So the data don't show river circles keeping their water birds through a freeze differently from lake circles.

The species behind each clear effect are in `pooled_fit.json`, and with every other run's under Every clear weather finding below.

#### Forecasting from the pooled fit

The fit above learns from the weather the counters recorded, which no forecast gives. So each held-out count is scored again with what a forecast can stand in for it: airport weather over the count hours, and effort from the counts before. The stand-ins are airport observations, not a forecast, so a live forecast's errors run larger by however far the forecast misses them.

**Stand-ins for the counters' fields.** On count day the forecast reads, over 7 a.m. to 5 p.m. local time, the NWS hourly forecast within a week and Open-Meteo's past it. Past counts read the same hours from the airport reports (MSP, then FCM, for Bloomington). How far each was from what Bloomington's counters recorded, on its 50 scored counts:

| Counters' field | Stand-in | Mean absolute error | Counters minus stand-in, mean | Error with that offset added | Offset used |
|---|---|---|---|---|---|
| Low temperature | lowest count-hour temperature | 2.8 °F | -1.3 °F | 2.7 °F | yes |
| High temperature | highest count-hour temperature | 2.3 °F | -0.2 °F | 2.4 °F | no |
| Strongest wind | strongest count-hour sustained wind | 6.0 mph | -5.3 mph | 4.5 mph | yes |
| Snow depth | the count-day depth estimate | 2.2 in | +1.3 in | 2.3 in | no |

Each offset's error takes the offset from the other counts. An offset is added only where that lowers the error. Counters record about 5 mph less wind than the airport: they walk in woods and along streets, not across open runways. The count hours fit better than the whole day: over the whole day the low was off by 4.3 °F and the high by 3.2 °F.

| Counters' field | Stand-in | Counts with both | Matched | Counters recorded some | Stand-in had some |
|---|---|---|---|---|---|
| Snow falling (none, light, heavy) | heaviest snow in the count hours | 32 | 27 | 12 | 11 |
| Rain falling (none, light, heavy) | heaviest rain or drizzle in the count hours | 31 | 30 | 3 | 4 |
| Fog | fog in any count hour | 50 | 43 | 2 | 9 |

The airport reports' weather codes stand in for the forecast's: light (`-`) is light, moderate or heavy is heavy, freezing rain is rain, and mist (`BR`) isn't fog. A count's snow and rain are compared only when its airport reports carry weather codes. In the forecast, the NWS weather layer counts only coverage words that say it will happen (likely, definite, areas, and the like), never a "chance". Fog is called far more often by the airport than by the counters, so fog rarely matches when it is called.

**Water ice, learned from the region.** No forecast gives ice, so the fit estimates each count's still and moving water level (0 open to 3 frozen) from what is known by count day, learned from every circle in the pooled fit that recorded it, about 6,000 counts for each. The inputs:

- freezing degree-days over the 7, 14, and 28 days before the count, and thaw degree-days over the last 7, from IEMRE's daily high and low at the circle's center (a day's mean is the midpoint of its high and low; degree-days are measured from 32 °F);
- count-day low, high, and snow depth, as the counters recorded them for the region's counts, and as the airport stand-ins give them for the circle's held-out counts;
- the circle's usual level: its mean over its other counts, so a count's own level never reaches its input.

Two forms are fitted on standardized inputs: a straight line, clipped to the scale, and a multinomial logistic fit read as its expected level. Bloomington also tracks lakes, so each form is also scored with the share of its tracked lakes DNR reported frozen by the day before, as an input of its own: the circle's slope of its other years' misses on that share. The share never stands in for the counters' entry. They often disagree: the counters' entry covers ponds and backwaters across the circle, which freeze before the big lakes DNR tracks. Each count year is left out of every circle in turn, and Bloomington's held-out count is estimated from its stand-ins:

| Leave-one-year-out mean absolute error, in levels | Still water (50 counts) | Moving water (49 counts) |
|---|---|---|
| The other counts' mean level | 0.891 | 0.661 |
| A straight line on the usual level alone | 0.885 | 0.668 |
| Straight line | 0.783 | 0.704 |
| Logistic | **0.755** | 0.690 |
| Straight line, with the DNR lakes share | 0.805 | 0.697 |
| Logistic, with the DNR lakes share | 0.777 | 0.686 |

Ice is estimable only when the best estimate cuts the mean's error by at least a tenth, since the best of four, picked after scoring them, runs optimistic. Still water passes: the logistic fit cuts the error by 15%, and the usual level alone gains almost nothing, so the weather before the count carries it. The DNR share makes each form worse: it is 1.0 on most counts and below 1 on only 8, so it carries little Bloomington's counters don't already show. Moving water fails: every estimate does worse than the mean, so the cold before the count tells little about whether Bloomington's moving water froze. So the forecast estimates still water and keeps moving water at the fitted counts' mean, as the fit reads a count that didn't record it.

Each held-out year's estimate takes the form the other years' errors pick, and passes the gain on those alone. Those errors come from region fits that kept the held-out year, so the year still pulls on its pick through them, but its level never reaches its estimate. `pooled_fit.json` gives these errors for any circle under `forecast.water_ice`, and the forecast shows the expected still and moving water among its inputs.

**Effort.** Each held-out count takes the mean of the 5 counts before it with a value, for each kind of party hours, and the forecast takes the 5 before the count year. Participants stay as recorded, as everywhere above; the forecast takes `--participants` or the 5-count mean.

**One strength.** The forecast fits Bloomington once, on every year, at one strength for each model: the one that scored best over the 50 counts with the recorded weather, 100 for chances and 300 for numbers. The per-year pick above chose these same strengths in all 50 years, so taking the one after seeing the scores adds no optimism here.

**Scores with the stand-ins**, on the same 50 counts. Still water takes its held-out estimate; before it, the stand-ins left water ice at the mean:

| | Without weather | Pooled, recorded weather | Pooled, stand-ins, ice at the mean | Pooled, stand-ins, still water estimated |
|---|---|---|---|---|
| 71 chance species, mean Brier score | 0.150 | 0.148 | 0.147 | 0.147 |
| 72 number species, mean squared error of log(number + 1) | 0.754 | 0.723 | 0.739 | 0.736 |

| Fixed strength, with stand-ins and still water estimated | 1 | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|
| Chances, mean Brier score | 0.174 | 0.161 | 0.151 | 0.148 | 0.147 | 0.147 |
| Numbers, mean squared error | 1.107 | 0.988 | 0.858 | 0.779 | 0.744 | 0.736 |

The ice estimate wins back about a fifth of the numbers' loss to the stand-ins, 0.739 to 0.736, and leaves chances at 0.147 (0.1471 both ways). Both are small next to the noise on 50 counts.

With the stand-ins, the pooled fit still beats the version without weather on both. Numbers lose about half their gain, since the stand-ins miss the recorded weather. Chances do as well as with the recorded weather, which is within noise on 50 counts. So `pooled-fit --model` adds the pooled fit to Bloomington's model file, and the forecast takes each of its 71 chance and 72 number species from it. The rest keep the current model. A circle whose pooled fit doesn't beat the version without weather with its stand-ins keeps the current model alone.

The species total takes the pooled fit's own held-out check: its error on the 50 counts with the stand-ins, with each species not in the fit at its found rate over the 10 counts before.

**This year's push.** For each pooled species, the forecast also gives each weather input's push: its chance and number with this year's forecast compared with the same with that input at the fitted counts' mean, the level a standardized input reads as 0, and every other input as forecast. An input's open-water interaction is that input times the circle's open-water share, so it goes to 0 with it. Each push is marked clear when the species' regional effect of that input, or of its open-water interaction, is clear as above. The push is one input at a time: the inputs share signal (the low and the high, ice and the cold before the count), so pushes don't add up to the gap between the forecast and one with every input at its mean. And ice is held at its estimate, not re-estimated from the input set to its mean. These pushes are the forecast's own arithmetic, not new tests.

#### Michigan and Illinois, tested

[`pooled_fit.json`](../results/pooled_fit.json) (run A), [`pooled_fit_b_mi.json`](../results/pooled_fit_b_mi.json), [`pooled_fit_c_mi_north_il.json`](../results/pooled_fit_c_mi_north_il.json), and [`pooled_fit_d_mi_il.json`](../results/pooled_fit_d_mi_il.json), from `cbc-forecast pooled-fit`, compared with `cbc-forecast compare-pooled` (see the [README](../README.md#learn-weather-from-nearby-circles)).

More circles give the regional fit more counts to learn weather from. But Michigan's lake-effect snow and open Great Lakes may pull the shared weather effects away from what holds at Bloomington. So the fit above was run four times with nothing changed but the regions, each scored on the same 50 counts:

| Run | Regions | Circles | Counts |
|---|---|---|---|
| A | Minnesota, Wisconsin, Iowa | 187 | 6,557 |
| B | A plus Michigan | 264 | 9,156 |
| C | B plus the Illinois circles north of 40.7° N | 297 | 10,309 |
| D | B plus all of Illinois | 333 | 11,446 |

Michigan adds 77 circles and 2,599 counts. All of Illinois adds 69 circles and 2,290 counts; north of 40.7° N, 33 circles and 1,153 counts, after the cutoff left out 83 of the download's 163 Illinois circles. Circles count here as above, with at least 10 fitted counts. Each run picked the same strengths, 100 for chances and 300 for numbers, in all 50 years.

**The rule, set before the runs.** The comparison is on what ships: the pooled fit fed forecast stand-ins at the forecast strength. For each held-out year, the run's score minus run A's; the mean of those 50 differences; and its 95% range from 10,000 resamplings of the 50 years, with a fixed seed. A run beats A when its range for numbers stays below zero and its chances score is no worse than A's. The smallest region set that beats A is picked, and D only if it beats C the same way.

**Scores on the same 50 counts.** Lower is better:

| | A | B | C | D |
|---|---|---|---|---|
| Chances, recorded weather | 0.1482 | 0.1477 | 0.1476 | 0.1474 |
| Chances, stand-ins | 0.1471 | 0.1466 | 0.1465 | 0.1466 |
| Numbers, recorded weather | 0.723 | 0.721 | 0.720 | 0.720 |
| Numbers, stand-ins | 0.739 | 0.737 | 0.736 | 0.738 |

**Year by year, with the stand-ins:**

| Compared | Chances: mean difference (95% range) | Numbers: mean difference (95% range) | Beats? |
|---|---|---|---|
| B minus A | -0.0004 (-0.0010 to +0.0001) | -0.0023 (-0.0069 to +0.0021) | no |
| C minus A | -0.0005 (-0.0012 to +0.0001) | -0.0028 (-0.0080 to +0.0020) | no |
| D minus A | -0.0004 (-0.0012 to +0.0002) | -0.0014 (-0.0081 to +0.0051) | no |
| D minus C | +0.0001 (-0.0001 to +0.0003) | +0.0013 (-0.0006 to +0.0037) | no |

Every added set scores a little better than A on both, but no numbers range stays below zero. The gains are a few thousandths, while year-to-year swings span zero. With the stand-ins, all of Illinois does slightly worse than its northern half: chances 0.1466 vs. 0.1465, numbers 0.738 vs. 0.736.

**Clear regional effects.** Clear as above, adjusted over the same 1,148 effects for chances and 1,116 for numbers in every run. More counts make more effects clear: 131 for chances in A, 200 in B, 207 in C, and 224 in D; 267 for numbers in A, then 324, 335, and 358. For the weather inputs, clear lower and clear higher:

| Input | Chances A | B | C | D | Numbers A | B | C | D |
|---|---|---|---|---|---|---|---|---|
| Moving water frozen | 12, 0 | 14, 0 | 13, 0 | 15, 0 | 12, 1 | 16, 1 | 13, 1 | 17, 1 |
| Still water frozen | 5, 2 | 11, 7 | 11, 6 | 11, 7 | 10, 7 | 13, 9 | 12, 12 | 13, 12 |
| Snow depth | 8, 2 | 7, 4 | 10, 5 | 11, 4 | 14, 6 | 13, 8 | 15, 7 | 15, 8 |
| Strongest wind | 3, 0 | 7, 0 | 9, 1 | 8, 0 | 20, 1 | 28, 1 | 31, 1 | 31, 1 |
| Rain falling | 2, 0 | 5, 0 | 8, 0 | 8, 0 | 13, 0 | 17, 0 | 18, 0 | 20, 0 |
| Snow falling | 2, 0 | 2, 0 | 3, 0 | 3, 0 | 8, 4 | 13, 5 | 11, 5 | 12, 5 |
| Fog | 1, 0 | 3, 0 | 3, 0 | 5, 0 | 6, 0 | 10, 0 | 8, 0 | 8, 0 |
| High temperature | 1, 3 | 0, 4 | 0, 2 | 1, 2 | 2, 9 | 4, 6 | 5, 5 | 5, 10 |
| Low temperature | 0, 1 | 3, 2 | 2, 2 | 3, 2 | 2, 2 | 1, 3 | 1, 3 | 2, 4 |

**Gull, waterfowl, and snow effects that changed.** Each gull or waterfowl weather effect, and each snow depth or snow falling effect, clear in A, checked in the other runs. None is clear with the opposite sign in any run. Some stop being clear: 14 from A to B, 20 from A to C, 14 from A to D. From A to B:

- Chances: snow depth for Merlin and Rough-legged Hawk, snow falling for Peregrine Falcon, moving water frozen for Northern Pintail.
- Numbers: snow depth for Belted Kingfisher, Glaucous Gull, and Merlin; snow depth times open water for Canada Goose; snow falling for Purple Finch and Red-winged Blackbird; still water frozen, and moving water frozen times open water, for Snow Goose; the low for Iceland Gull; rain for Mallard.

Far more effects become clear than stop. So Michigan doesn't turn Bloomington's gull and waterfowl slopes around, but it does move some of them enough to lose them.

**The pick: Minnesota, Wisconsin, and Iowa stay.** No added set beats A by the rule above, so the forecast keeps run A, and Bloomington's model file and the numbers above stay as they were. C comes closest, but a gain of 0.003 in numbers with a range from -0.008 to +0.002 can't be told from noise on 50 counts.

#### Cloud, wind direction, and weakest wind, tested

[`pooled_fit_cloud_cover.json`](../results/pooled_fit_cloud_cover.json), [`pooled_fit_wind_direction.json`](../results/pooled_fit_wind_direction.json), and [`pooled_fit_min_wind.json`](../results/pooled_fit_min_wind.json), from `cbc-forecast pooled-fit --add-weather`, each compared with [`pooled_fit.json`](../results/pooled_fit.json) by `cbc-forecast compare-pooled` (see the [README](../README.md#learn-weather-from-nearby-circles)).

The download has three more of the counters' weather fields the fit above leaves out. Each was added to run A as its own shared weather term, with its open-water effect for waterfowl and gulls, and run on the same circles and counts:

- **Cloud cover.** The morning and afternoon cloud, each 0 clear, 1 partly clear or partly cloudy, 2 cloudy, averaged over the two. Fog and local fog count as cloudy, since they hide the sky the same way.
- **Wind direction.** The compass point as its north part and east part, the cosine and sine of the direction it blows from, so north and northwest sit next to each other instead of at two ends of a scale. Calm and variable are 0 on both.
- **Weakest wind.** The weakest wind the counters recorded.

A value a count lacks takes the mean of the fitted counts, as above.

**The rule, set before the runs.** A term ships when the fit with it, fed the forecast stand-ins at the forecast strength, scores no worse than run A on both chances and numbers over the same 50 held-out counts. The cloud and weakest-wind runs picked 100 for chances and 300 for numbers in all 50 years, as A did. The direction run picked 300 for chances in 2 years and 100 for numbers in 1; its forecast strengths stayed 100 and 300.

**Stand-ins.** Each takes the same count hours, 7 a.m. to 5 p.m., from the airport reports, and in a forecast from NWS or Open-Meteo:

- Cloud: each report's highest-coverage sky layer, clear or few 0, scattered 1, broken, overcast, or a sky hidden by fog 2. A forecast's sky cover percent is 0 at 25% or less, 1 at 50% or less, else 2. An hour with fog counts as cloudy. An hour whose sky code is unreadable is skipped. Each half of the count hours takes its mean, rounded to the nearest level with a half rounding up, and the two halves are averaged, as the counters' fields are.
- Direction: the count hours' winds added as arrows, each as long as its speed, and the sum snapped to the nearest of 8 compass points. Calm only when every count hour is calm.
- Weakest wind: the weakest sustained wind in the count hours.

How far each was from what Bloomington's counters recorded:

| Counters' field | Counts with both | Matched | Counters recorded some | Stand-in had some |
|---|---|---|---|---|
| Cloud cover (0, 0.5, 1, 1.5, 2) | 47 | 22 | 38 | 42 |

| Counters' field | Counts with both | Counters calm or variable | Stand-in calm | Same point | Within one point |
|---|---|---|---|---|---|
| Wind direction | 47 | 17 | 0 | 15 | 22 |

| Counters' field | Mean absolute error | Counters minus stand-in, mean | Error with that offset added | Offset used |
|---|---|---|---|---|
| Weakest wind | 3.6 mph | -2.0 mph | 3.6 mph | no |

The counters call 17 of 47 counts calm or variable, and the airport never has every count hour calm. Of the 30 with a direction, 15 match the airport's point and 22 are within one.

**Scores on the same 50 counts.** Lower is better:

| | A | A plus cloud | A plus direction | A plus weakest wind |
|---|---|---|---|---|
| Chances, recorded weather | 0.1482 | 0.1484 | 0.1484 | 0.1483 |
| Chances, stand-ins | 0.1471 | 0.1472 | 0.1475 | 0.1475 |
| Numbers, recorded weather | 0.723 | 0.725 | 0.721 | 0.723 |
| Numbers, stand-ins | 0.736 | 0.737 | 0.732 | 0.735 |

**Year by year, with the stand-ins:**

| Compared | Chances: mean difference (95% range) | Numbers: mean difference (95% range) | Ships? |
|---|---|---|---|
| Cloud minus A | +0.0001 (-0.0001 to +0.0003) | +0.0010 (-0.0010 to +0.0028) | no |
| Direction minus A | +0.0004 (-0.0000 to +0.0009) | -0.0040 (-0.0106 to +0.0033) | no |
| Weakest wind minus A | +0.0004 (-0.0000 to +0.0008) | -0.0012 (-0.0040 to +0.0017) | no |

None ships. Cloud cover does slightly worse on both. Wind direction and the weakest wind help numbers a little and cost chances a little, and the rule takes neither trade. Each change is a few ten-thousandths for chances and a few thousandths for numbers, within the noise on 50 counts.

**Clear regional effects.** Clear as above, adjusted over every effect in each run. Clear lower and clear higher:

| Input | Chances | Numbers |
|---|---|---|
| Cloud cover | 0, 0 | 1, 7 |
| Wind from the north | 0, 1 | 0, 1 |
| Wind from the east | 0, 0 | 1, 0 |
| Weakest wind | 2, 0 | 5, 2 |

Cloudy days go with more Blue Jays, juncos, cardinals, doves, Downy and Hairy Woodpeckers, and Northern Shrikes counted, and fewer Red-tailed Hawks. A north wind goes with more Merlins found and counted. A light wind goes with more owls: the weakest wind lowers the chances and numbers of Barred and Great Horned Owls. In that run, the strongest wind's 20 clear effects on numbers fall to 10, since the two winds share much of their signal. No open-water effect of the new terms is clear. Adding a term also moves a few clear effects of the others: 2 to 5 gull, waterfowl, or snow effects clear in A stop being clear in each run, and none flips sign.

**The pick: run A stays.** The forecast and Bloomington's model file keep the 13 terms above. `pooled_fit.json` is run A again, with the same scores, now listing its terms.

#### Snow depth by open country, tested

[`pooled_fit_open_country.json`](../results/pooled_fit_open_country.json), from `cbc-forecast pooled-fit --open-country-snow`, compared with [`pooled_fit.json`](../results/pooled_fit.json) by `cbc-forecast compare-pooled` (see the [README](../README.md#learn-weather-from-nearby-circles)).

Snow depth is Snow Bunting's strongest regional effect: more found with deeper snow, +0.40 in run A. Bloomington's own counts find it more often with no snow on the ground. One idea: deep snow pushes open-country birds onto plowed roadsides in farm circles, where car parties find them, while in a mostly developed circle they turn up on bare open ground in snowless years. Run A shares one snow slope across circles, so it can't see that.

**Open country.** Each circle's share of cultivated crops, pasture and hay, and grassland (NLCD classes 82, 81, and 71) inside the 15-mile circle around its center in the Audubon download, from 2025 Annual NLCD land cover, the same source Bloomington's land cover comes from. One year per circle, since cover changes slowly next to the snow signal. 412 of the 416 circles in the three states have a share. The other 4 reach into Canada, outside the NLCD grid, and sit at the mean. The mean over circles is 47%. Bloomington's is 2%.

**The term.** Snow depth times the circle's open-country share, measured from the mean share, for every species, as the open-water share works for waterfowl and gulls. Its effect is per standard deviation of snow depth (6 inches) per unit of share. A circle's snow effect is the snow depth effect plus that times its share less the mean, so Bloomington's is the snow depth effect minus 0.45 times the open-country effect. Everything else is run A.

**The rule, set before the run.** The term ships when the fit with it, fed the forecast stand-ins at the forecast strength, scores no worse than run A on both chances and numbers over the same 50 held-out counts. It picked 100 for chances and 300 for numbers in all 50 years, as A did.

**Scores on the same 50 counts.** Lower is better:

| | A | A plus snow by open country |
|---|---|---|
| Chances, recorded weather | 0.1482 | 0.1482 |
| Chances, stand-ins | 0.1471 | 0.1473 |
| Numbers, recorded weather | 0.723 | 0.725 |
| Numbers, stand-ins | 0.736 | 0.739 |

| Compared | Chances: mean difference (95% range) | Numbers: mean difference (95% range) | Ships? |
|---|---|---|---|
| Open country minus A | +0.0002 (-0.0001 to +0.0005) | +0.0026 (+0.0004 to +0.0048) | no |

It doesn't ship. Chances do slightly worse, and numbers do worse by more than the noise: the whole range sits above zero.

**What the regional fit found.** The interaction is real for some species. Clear as above, adjusted over every effect in the run: 4 clear for chances (3 higher, 1 lower, of 71) and 9 for numbers (6 higher, 3 lower, of 72). The species the issue named:

| Species | Model | Snow depth | Snow depth by open country | Snow effect at Bloomington |
|---|---|---|---|---|
| Snow Bunting | chances | +0.57 (SE 0.07) | **+1.33** (SE 0.20) | -0.03 |
| Horned Lark | chances | +0.40 (SE 0.10) | +0.30 (SE 0.19), not clear | +0.27 |
| Rough-legged Hawk | chances | -0.16 (SE 0.08), not clear | **+0.74** (SE 0.16) | -0.49 |
| Rough-legged Hawk | numbers | -0.03 (SE 0.02), not clear | **+0.26** (SE 0.05) | -0.14 |

Bold is clear. Run A had Snow Bunting at +0.40 and Horned Lark at +0.39 for snow depth, and Rough-legged Hawk at -0.21, clear. Snow Bunting and Horned Lark are found on too few Bloomington counts for a number model, and Lapland Longspur on too few for either, so the fit has none for them.

- **Snow Bunting.** The idea holds in the region: in farm circles deep snow goes with many more Snow Buntings found, and at Bloomington's share the snow effect is about 0. That fits Bloomington's own counts better than run A's +0.40, yet the held-out chances don't improve.
- **Rough-legged Hawk.** The same shape: in open country deep snow goes with more found and counted, and in developed circles with fewer. Run A's clear negative slope was the developed circles' side.
- **Other species whose snow effect changes clearly.** Chances: Peregrine Falcon higher with more open country, American Herring Gull lower. Numbers: Ring-necked Pheasant, House Sparrow, Northern Cardinal, Peregrine Falcon, and Sharp-shinned Hawk higher; Canada Goose, Mallard, and American Kestrel lower.

The other weather effects barely move: snow depth itself loses 1 clear lower effect for chances and 1 clear higher for numbers, and moving water frozen trades 1 clear lower for 1 clear higher in numbers. Three gull, waterfowl, or snow effects clear in A stop being clear: snow depth for Rough-legged Hawk chances, now carried by its interaction, snow depth for Hairy Woodpecker numbers, and snow falling for Black-capped Chickadee numbers.

**The pick: run A stays.** The interaction describes the region well for a few open-country species, but it makes Bloomington's held-out predictions worse, so the forecast and Bloomington's model file keep the 13 terms above. `pooled-fit --open-country-snow` stays as a test and refuses `--model`.

#### Every clear weather finding

[`species_weather_findings.json`](../results/species_weather_findings.json), from `cbc-forecast species-findings` (see the [README](../README.md#learn-weather-from-nearby-circles)), lists by species every clear regional weather effect from the eight runs above: run A, the three Michigan and Illinois runs, the cloud cover, wind direction, and weakest wind runs, and snow depth by open country. Each names its input, direction in words (more or fewer found for chances, more or fewer counted for numbers), effect, standard error, adjusted p, model, and run, and whether the forecast uses that run: only run A. Clear is as above, adjusted over every effect in its own run, so an effect clear in one run and not another may sit near the line. Effort effects are left out. Over Bloomington's species there are 1,504 such effects on 82 species, most repeated across runs. Each says what went with more or fewer of a species found or counted on the region's counts, not why.

### The number when found

Two ways to forecast the number on a count that finds the species were tried, each scored by the mean squared error of log(number + 1) on Bloomington's held-out counts that found the species, leaving each year out as everywhere else:

- **Divided through.** The number model's prediction over the species' chance. A miss adds 0 to log(number + 1), so its mean over every count is the chance times its mean when found.
- **Found only.** The same model fitted only to the counts that found the species, with the same inputs. In the pooled fit, the circle's found-only fit is pulled toward regional effects that are themselves fitted on the region's counts that found the species, with the strength picked per held-out year as for numbers.

These ran on the Audubon load. Bloomington's own fit, on its 59 scored counts, 80 species, and the 2,914 held-out counts that found one of them:

| | Mean squared error of log(number + 1) on counts that found the species |
|---|---|
| Typical number over every count, version without weather | 0.879 |
| Typical number over every count, version with weather | 0.874 |
| Divided through, without weather | 0.703 |
| Divided through, with weather | 0.846 |
| Found only, without weather | 0.667 |
| Found only, with weather | 0.692 |
| Found only, versions the tests pick | 0.641 |

Found only beats dividing through for 64 of the 80 species without weather. Dividing through carries the chance's own miss into the number, most for a species found rarely, where a small change in its chance moves the number a lot.

The pooled fit's 72 number species on its 50 scored counts, with forecast stand-ins, and the 2,446 held-out counts that found one of them, as the mean over species of each one's mean squared error:

| | Mean squared error of log(number + 1) on counts that found the species |
|---|---|
| Typical number over every count, pooled | 0.869 |
| Divided through: the pooled number over the pooled chance, or the found rate for a species found nearly every year | 0.730 |
| Found only, pooled, strength picked per year | 0.629 |
| Found only, Bloomington alone, versions the tests pick | 0.602 |
| Found only, Bloomington alone, versions the tests pick without their added measure | 0.608 |

The pooled found-only fit beats dividing through for 50 of the 72. Bloomington's own found-only fit scored a little better on the same counts and species, and the forecast first took it for pooled species, without its added measure. That put the number when found on a different model and inputs from the number over every count: no forecast weather, no pooled effects. On the site's December 19 forecast, 20 species, nearly all found almost every year, showed a number when found below their number over every count, which can't be right, since the number over every count averages in the misses as 0. House Finch read 248 over every count at a 97% chance, and 105 when found. The same code run here on December 11, with that morning's forecast, showed 30.

**The pick: found only, from the same model as the number over every count.** A species whose number comes from the pooled fit takes the pooled found-only fit, at its own strength (100, the one that scores best on the found counts with the recorded weather), fed the same forecast weather and stand-ins. Every other species takes its picked version's found-only fit with its added measure. Where the found-only prediction falls below the number over every count, it is raised to it, in the forecast and in the held-out scores.

Re-scored on the Audubon load, with forecast stand-ins for the pooled fit:

| Mean squared error of log(number + 1) on held-out counts that found the species | Before | After |
|---|---|---|
| Bloomington's 80 species, 2,914 found counts | 0.6412 (found only, versions the tests pick) | 0.6421 (the same, raised) |
| The pooled fit's 72 species, 2,446 found counts | 0.6080 (Bloomington's own found-only fit without the added measure, from the comparison above) | 0.6294 (pooled found only, raised) |

On the pooled species, without the raise the pooled found-only fit scores 0.6292, and the number over every count 0.8693. On the 50 of them with a pooled chance, dividing through scores 0.8219 and the raised pooled found-only fit 0.6752, so dividing through stays behind.

The raise fires on 264 of Bloomington's 2,914 held-out found counts and on 637 of the pooled fit's 2,446, mostly species found almost every year, where the two fits nearly agree. In the December 19 forecast run on December 11, it raises 23 species' numbers when found to their number over every count, and none is left below it. House Finch now reads 226 both ways at a 96% chance, Canada Goose 2,265 over every count and 2,374 when found, and American Kestrel 0.4 and 2.3 at 50%.

Holding added measures to their fitted range changes no species' held-out score for chances (75 species) or numbers (80) at 4 decimal places, since a held-out year rarely falls far past the other years' range. It moves some permutation tests' real changes and p-values in the third or fourth decimal place, and no test passes or fails differently, so every species keeps its version and measure.

The 80% range when found is checked as the other ranges are, leaving each held-out year's own error out of the percentiles, over the years that found the species. The actual number lands inside it on 74% of those counts, averaged over the 80 species. That's short of 80%, and further short than the range over every count (77%), since a species has fewer found counts to set its percentiles from.

Bloomington's found-only scores are in [`numbers.json`](../results/numbers.json) under `when_found`, and in [`numbers.csv`](../results/numbers.csv), after a refit. The pooled ones, with dividing through for comparison, are in `pooled_fit.json` under `when_found`. The divided-through rows for Bloomington's own fit in the first table come from a one-time comparison on the same folds.

> CBC data assets are provided by the National Audubon Society and through the generous efforts of Birds Canada and countless volunteers across the Western Hemisphere.

## Known limits

- **Small sample.** 58 scored counts and 40 tests per family (48 for group totals, 64 for each weather detail family, on 59 scored counts from the Audubon fit). 69 species are found in too few or too many years to model, and the tests can only catch large group effects. A pass at adjusted p near 0.05 is a lead, and a fail doesn't show a measure has no effect.
- **Selection on the same years.** The penalty strengths, the measures each group takes, and the ranges all come from the same 58 held-out years they're scored on. Scores run a little optimistic, and the species total's 80% range is probably a little narrow.
- **Found or not versus how many.** The chance model only sees whether a species was found. A species found nearly every year gets its found rate as its chance, so weather can reach it only through its number. Gulls show the gap: weather fails for gull chances and passes for gull numbers.
- **Open water is always in the circle.** The Minnesota River runs through the circle and meets the Mississippi inside it at Fort Snelling, and the rivers stay open when the lakes freeze. So even a count with every tracked lake frozen has some open water in the circle. Lake ice and freezing degree-days measure how much open water is gone, never whether it's all gone, and the "last open water" effect that would push waterfowl and gulls together can't be tested cleanly here.
- **Effort beyond turnout is tested only on the Audubon load.** The fit behind these numbers loaded the MOU's published results, which give no party hours, so there a count with the same turnout but more hours in the field looks the same to the models. The Audubon load tests party hours and five more effort measures, and none passes for chances or species numbers on Bloomington's 58 counts with values. The forecast's participant number and effort are 5-count means unless the compiler gives them.
- **The MOU's participant counts are read from a chart.** For the MOU's counts, the per-year count comes from the line on its published species charts, corrected for years the weather summary lists twice. Years with placeholder entries or uneven values keep an estimate and are flagged as approximate.
- **The forecast doesn't compute the weather details yet.** None passes for any group now. One that passed later would have no value before a count, and its group would take the version without it, even where a candidate also passed and lost to it.
- **Scores use what was observed.** Validation feeds each past year its observed weather and recorded turnout. A real forecast uses the NWS forecast and a 5-count turnout mean, so its errors run larger by however far those inputs miss.
- **Forecasts more than a week out are much less reliable.** Past the NWS range the weather inputs come from Open-Meteo's longer-range forecast, and the output says so with how many days out the count is.
- **Snow depth before a count is rough.** The forecast adds forecast snowfall to the latest observed depth, with no settling or melt.
- **Added measures may be a few days staler before a count.** Past counts use the day before the count, while the forecast often runs several days ahead. A tracked lake with no ice-in reported yet counts as open, so if DNR's reports lag the freeze-up, the share reads low. Past counts instead leave out a lake with no ice-in all winter, which uses reports from after the count.
- **River ice is read from a data flag.** USGS marks a winter daily value `ESTIMATED` when ice affects the gauge, and upstream river ice counts those marks. The mark can also come from other estimates, it starts with the 1991 winter, and it comes only once a value is approved, which takes months. So the measure covers 35 of the 60 counts and has no value before a count; a forecast never uses it.
- **Regional freeze-up is tested on one load.** Its results come from the Audubon load. The fit behind the other results files loaded the MOU's published results and doesn't include it.
- **No seed crops in the model.** Redpolls, siskins, crossbills, and grosbeaks swing with northern seed crops, which the model doesn't see. The forecast shows the Finch Research Network's Winter Finch Forecast next to them but doesn't change any chance with it.
- **One circle's results.** Everything here is fitted and tested on Bloomington, except the regional effects under [Weather learned from nearby circles](#weather-learned-from-nearby-circles), which come from 187 circles. Another circle loads from its own Audubon download and runs the same way, but these results don't carry over to it.
- **The pooled fit forecasts from stand-ins.** It learns from the weather the counters recorded, and the forecast feeds it forecast weather over the count hours in place of those fields, with still water estimated from the cold before the count and moving water at the mean. It was scored on airport observations standing in, not on past forecasts, so a live forecast misses by more. Fog and the falling-snow level match the counters least well.
