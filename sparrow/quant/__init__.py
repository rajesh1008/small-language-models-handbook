"""Number formats and quantisation helpers for Sparrow (Chapters 29–36)."""

from .formats import Format, FORMATS, bits_of, decode, encode
from .affine import Affine, from_minmax, error_report
from .granularity import GrainResult, per_tensor, per_row, per_column, per_block, compare
from .calibrate import Range, absmax_range, percentile_range, mse_search_range, report_on, smooth_channels
from .gptq import hessian, rtn_weight, gptq_weight, hadamard, rotate_weight_and_acts, awq_channel_scales, apply_awq_scales, hqq_fit, GptqResult
from .qat import StraightThroughSnap, fake_quant, affine_from_tensor, FakeQuantLinear, train_fake_quant_linear, QatReport
