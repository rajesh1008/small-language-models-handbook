"""Number formats and quantisation helpers for Sparrow (Chapters 29–36)."""

from .formats import Format, FORMATS, bits_of, decode, encode
from .affine import Affine, from_minmax, error_report
from .granularity import GrainResult, per_tensor, per_row, per_column, per_block, compare
from .calibrate import Range, absmax_range, percentile_range, mse_search_range, report_on, smooth_channels
