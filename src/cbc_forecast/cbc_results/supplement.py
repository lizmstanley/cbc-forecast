from collections.abc import Mapping, Sequence
from dataclasses import replace

from cbc_forecast.cbc_results.audubon import COUNT_NUMBER_OFFSET
from cbc_forecast.cbc_results.download import CircleDownload
from cbc_forecast.cbc_results.load import CountRecord, fetch_circle_results
from cbc_forecast.count_weather.codes import WeatherCodes
from cbc_forecast.count_weather.page import parse_weather_summary, weather_summary_url
from cbc_forecast.fetch import Fetcher


class SupplementConflictError(ValueError):
    """Two supplements give the same count newer than the download.

    @param first: the index of the earlier supplement in the settings' list.
    @param second: the index of the later one.
    """

    def __init__(self, count_number: int, first: int, second: int) -> None:
        super().__init__(
            f"supplements: count {count_number} comes from both supplement {first + 1} and"
            f" supplement {second + 1}; keep it in one supplement"
        )
        self.count_number = count_number
        self.first = first
        self.second = second


class SupplementYearError(ValueError):
    """A supplement's count year doesn't follow Audubon's count numbering.

    @param index: the supplement's index in the settings' list.
    """

    def __init__(self, count_number: int, count_year: int, index: int) -> None:
        super().__init__(
            f"supplements: supplement {index + 1} gives count {count_number} as {count_year},"
            f" but count {count_number} is {COUNT_NUMBER_OFFSET + count_number}"
        )
        self.count_number = count_number
        self.count_year = count_year
        self.index = index


def fetch_mou_supplement(
    fetcher: Fetcher, circle_id: int, current_names: Mapping[str, str], codes: WeatherCodes
) -> CircleDownload:
    """The MOU's published results and weather summary for the circle, every count year.

    @raises PageFormatError: a page does not parse.
    @raises UnknownWeatherCodeError: a weather summary code is not in the mapping file.
    @raises ChartFormatError: a species chart does not decode.
    @raises ParticipantMismatchError: two charts disagree on a year's participants.
    @raises SpeciesTableMismatchError: the species table disagrees with a results page.
    """
    results = fetch_circle_results(fetcher, circle_id, current_names, codes)
    url = weather_summary_url(circle_id)
    return CircleDownload(results, parse_weather_summary(fetcher.get_bytes(url), url, codes))


def with_supplements(
    download: CircleDownload, supplements: Sequence[CircleDownload]
) -> CircleDownload:
    """The download's counts, plus each supplement's counts newer than the download's last count,
    with the weather the supplement gives for them.

    Counts the download has come only from the download. MOU status marks and bird ids are left
    off supplement counts, since the download's counts have none to compare them with.

    @raises SupplementConflictError: two supplements give the same newer count.
    @raises SupplementYearError: a supplement's count year isn't 1899 plus its count number.
    """
    last = max(count.count_number for count in download.results.counts)
    added: dict[int, tuple[int, CountRecord]] = {}
    for index, supplement in enumerate(supplements):
        for count in supplement.results.counts:
            if count.count_number <= last:
                continue
            if count.count_year != COUNT_NUMBER_OFFSET + count.count_number:
                raise SupplementYearError(count.count_number, count.count_year, index)
            known = added.get(count.count_number)
            if known is not None:
                raise SupplementConflictError(count.count_number, known[0], index)
            added[count.count_number] = (index, _without_mou_marks(count))
    counts = tuple(count for _, count in (added[number] for number in sorted(added)))
    supplied_by = {number: index for number, (index, _) in added.items()}
    reported = {s.reported_name for count in counts for s in count.species}
    years = {count.count_year for count in counts}
    results = download.results
    return CircleDownload(
        results=replace(
            results,
            counts=results.counts + counts,
            unmapped_names=results.unmapped_names.union(
                *(s.results.unmapped_names & reported for s in supplements)
            ),
            approximate_participants=results.approximate_participants.union(
                *(s.results.approximate_participants & years for s in supplements)
            ),
        ),
        weather=download.weather
        + tuple(
            row
            for index, supplement in enumerate(supplements)
            for row in supplement.weather
            if supplied_by.get(row.count_number) == index
        ),
    )


def _without_mou_marks(count: CountRecord) -> CountRecord:
    return replace(
        count,
        species=tuple(replace(s, mou_bird_id=None, mou_status=None) for s in count.species),
    )
