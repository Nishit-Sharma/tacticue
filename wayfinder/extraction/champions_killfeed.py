"""Source-specific killfeed reader with conservative partial-row coverage."""
from dataclasses import dataclass, replace

from .contract import CoverageState
from .killfeed import KillfeedReader, KillfeedSample, OCRBox, _box_player, _UnreadableOCR


CHAMPIONS_LAYOUT_ID = "champions-2025-nrg-giantx-clip-killfeed-720p"


@dataclass(frozen=True)
class ChampionsKillfeedSample(KillfeedSample):
    incomplete: bool = False


class ChampionsKillfeedReader(KillfeedReader):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._source_roi_ocr = self._roi_ocr
        self._roi_ocr = self._record_roi_ocr if self._roi_ocr else None
        self._reads = None
        self._inspected = False
        self._outside_rows = False
        self._last_incomplete = False

    def _record_roi_ocr(self, pixels, roster):
        self._inspected = True
        self._reads = self._source_roi_ocr(pixels, roster)
        return self._reads

    def _read_roi_rows(self, crops, bounds, reads, roster, roi_height):
        self._outside_rows = any(not any(start <= (row.y + row.height / 2) * roi_height < end
            for start, end in bounds) for row in reads)
        results = []
        for pixels, (start, end) in zip(crops, bounds):
            matching = tuple(row for row in reads if start <= (row.y + row.height / 2) * roi_height < end)
            retried = False
            if not all(_box_player((row for row in matching if (row.x + row.width / 2 >= .55) == right), roster)
                       for right in (False, True)):
                try:
                    retry = self._source_roi_ocr(pixels, roster)
                except _UnreadableOCR:
                    retry = None
                if retry is not None:
                    retried = True
                    # Localized crops include the same small padding used by the base reader.
                    top = max(0, start - max(1, round(roi_height / self.row_count * .05)))
                    for row in retry:
                        if row.confidence < self.min_ocr_confidence:
                            continue
                        y = min(1.0, (top + row.y * pixels.shape[0]) / roi_height)
                        height = min(1.0 - y, row.height * pixels.shape[0] / roi_height)
                        if height > 0:
                            matching += (OCRBox(row.text, row.confidence, row.x, y, row.width, height),)
            rows = super()._read_roi_rows((pixels,), ((start, end),), matching, roster, roi_height)
            results.extend(replace(row, evidence=tuple(
                'ocr-crop:full-roi+row-retry' if value == 'ocr-crop:full-roi' else value
                for value in row.evidence)) if retried else row for row in rows)
        return results

    def read(self, frame, layout, roster, **kwargs):
        if layout is not None and (
            layout.layout_id != CHAMPIONS_LAYOUT_ID or frame.source_id not in layout.source_sha256
        ):
            layout = None
        if self._last_incomplete:
            self._cache_rows = ()
        self._inspected = False
        self._outside_rows = False
        sample = super().read(frame, layout, roster, **kwargs)
        read = sum(not row.teammates for row in sample.rows)
        if sample.coverage != CoverageState.VISIBLE:
            self._last_incomplete = False
        elif self._inspected:
            count = self._cache_key[-1] if self._cache_key else 0
            self._last_incomplete = (count > 0 and read < count) or self._outside_rows or (
                count == 0 and (self._reads is None or bool(self._reads)))
        elif self._roi_ocr is None:
            count = self._cache_key[-1] if self._cache_key else 0
            self._last_incomplete = count == 0 or read < count
        # A cached localized row cannot prove that no unlocalized row appeared elsewhere.
        incomplete = self._last_incomplete or (sample.coverage == CoverageState.VISIBLE
            and self._roi_ocr is not None and not self._inspected)
        return ChampionsKillfeedSample(sample.source_id, sample.timestamp_ms, sample.round_id,
            sample.coverage, sample.layout_id, sample.layout_version, sample.rows, incomplete)
