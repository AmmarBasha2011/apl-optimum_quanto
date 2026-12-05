"""مولّد تلقائياً — مكتبة optimum_quanto لـ APL.

مكتبة optimum للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية optimum، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

OPTIMUM_QUANTO_FUNCS = {
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_تينسور": "optimum.quanto.tensor.activations.qbytes.ActivationQBytesTensor",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_تينسور_كوانتيز": "optimum.quanto.tensor.activations.qbytes.ActivationQBytesTensor.quantize",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_كوانتيزير": "optimum.quanto.tensor.activations.qbytes.ActivationQBytesQuantizer",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_كوانتيزير_باكوارد": "optimum.quanto.tensor.activations.qbytes.ActivationQBytesQuantizer.backward",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_كوانتيزير_فوروارد": "optimum.quanto.tensor.activations.qbytes.ActivationQBytesQuantizer.forward",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_جلب_قبيتيستينسور_وب_ديسباتش": "optimum.quanto.tensor.activations.qbytes_ops.get_qbytestensor_op_dispatch",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_ريجيستير_قبيتيستينسور_وب": "optimum.quanto.tensor.activations.qbytes_ops.register_qbytestensor_op",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_كانوت_م": "optimum.quanto.tensor.activations.qbytes_ops.cannot_mm",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_هل_سكالار": "optimum.quanto.tensor.activations.qbytes_ops.is_scalar",
    "وبتيموم_كوانتو_تينسور_اكتيفاتيونس_كوانتيزاتيون_كوانتيز_اكتيفاتيون": "optimum.quanto.tensor.activations.quantization.quantize_activation",
    "وبتيموم_كوانتو_تينسور_باكيد_باك_ويغتس": "optimum.quanto.tensor.packed.pack_weights",
    "وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور": "optimum.quanto.tensor.packed.PackedTensor",
    "وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_باك": "optimum.quanto.tensor.packed.PackedTensor.pack",
    "وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_حمّل_فروم_حالة_قاموس": "optimum.quanto.tensor.packed.PackedTensor.load_from_state_dict",
    "وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_نومبي": "optimum.quanto.tensor.packed.PackedTensor.numpy",
    "وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_ونباك": "optimum.quanto.tensor.packed.PackedTensor.unpack",
    "وبتيموم_كوانتو_تينسور_فونكتيون_كوانتيزيد_لينير_فونكتيون": "optimum.quanto.tensor.function.QuantizedLinearFunction",
    "وبتيموم_كوانتو_تينسور_فونكتيون_كوانتيزيد_لينير_فونكتيون_باكوارد": "optimum.quanto.tensor.function.QuantizedLinearFunction.backward",
    "وبتيموم_كوانتو_تينسور_فونكتيون_كوانتيزيد_لينير_فونكتيون_فوروارد": "optimum.quanto.tensor.function.QuantizedLinearFunction.forward",
    "وبتيموم_كوانتو_تينسور_قبيتس_Q_بيتس_تينسور": "optimum.quanto.tensor.qbits.QBitsTensor",
    "وبتيموم_كوانتو_تينسور_قبيتس_Q_بيتس_تينسور_ديكوانتيز": "optimum.quanto.tensor.qbits.QBitsTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_قبيتيس_Q_بايتات_تينسور": "optimum.quanto.tensor.qbytes.QBytesTensor",
    "وبتيموم_كوانتو_تينسور_قبيتيس_Q_بايتات_تينسور_ديكوانتيز": "optimum.quanto.tensor.qbytes.QBytesTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور": "optimum.quanto.tensor.qtensor.QTensor",
    "وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_ديكوانتيز": "optimum.quanto.tensor.qtensor.QTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_ساف_إلى_حالة_قاموس": "optimum.quanto.tensor.qtensor.QTensor.save_to_state_dict",
    "وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_نومبي": "optimum.quanto.tensor.qtensor.QTensor.numpy",
    "وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_يكوال": "optimum.quanto.tensor.qtensor.QTensor.equal",
    "وبتيموم_كوانتو_تينسور_قتينسور_قفالباك": "optimum.quanto.tensor.qtensor.qfallback",
    "وبتيموم_كوانتو_تينسور_كور_اكسيس_إلى_ديم": "optimum.quanto.tensor.core.axis_to_dim",
    "وبتيموم_كوانتو_تينسور_كور_دتيب_معلومات": "optimum.quanto.tensor.core.dtype_info",
    "وبتيموم_كوانتو_تينسور_مجمّع_جمّع": "optimum.quanto.tensor.grouped.group",
    "وبتيموم_كوانتو_تينسور_مجمّع_مجمّع_شاب": "optimum.quanto.tensor.grouped.grouped_shape",
    "وبتيموم_كوانتو_تينسور_مجمّع_ونجراوب": "optimum.quanto.tensor.grouped.ungroup",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_أقصى_وبتيميزير_أقصى_وبتيميزير": "optimum.quanto.tensor.optimizers.max_optimizer.MaxOptimizer",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_أقصى_وبتيميزير_أقصى_وبتيميزير_وبتيميز": "optimum.quanto.tensor.optimizers.max_optimizer.MaxOptimizer.optimize",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_ابسماكس_وبتيميزير_ابسماكس_وبتيميزير": "optimum.quanto.tensor.optimizers.absmax_optimizer.AbsmaxOptimizer",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_ابسماكس_وبتيميزير_ابسماكس_وبتيميزير_وبتيميز": "optimum.quanto.tensor.optimizers.absmax_optimizer.AbsmaxOptimizer.optimize",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_افين_وبتيميزير_افين_وبتيميزير": "optimum.quanto.tensor.optimizers.affine_optimizer.AffineOptimizer",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_افين_وبتيميزير_افين_وبتيميزير_وبتيميز": "optimum.quanto.tensor.optimizers.affine_optimizer.AffineOptimizer.optimize",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_متماثل_وبتيميزير_متماثل_وبتيميزير": "optimum.quanto.tensor.optimizers.symmetric_optimizer.SymmetricOptimizer",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_متماثل_وبتيميزير_متماثل_وبتيميزير_وبتيميز": "optimum.quanto.tensor.optimizers.symmetric_optimizer.SymmetricOptimizer.optimize",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_هق_وبتيميزير_شرينك_لب_وب": "optimum.quanto.tensor.optimizers.hqq_optimizer.shrink_lp_op",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_هق_وبتيميزير_هق_وبتيميزير": "optimum.quanto.tensor.optimizers.hqq_optimizer.HqqOptimizer",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_هق_وبتيميزير_هق_وبتيميزير_وبتيميز": "optimum.quanto.tensor.optimizers.hqq_optimizer.HqqOptimizer.optimize",
    "وبتيموم_كوانتو_تينسور_وبتيميزيرس_وبتيميزير_وبتيميزير": "optimum.quanto.tensor.optimizers.optimizer.Optimizer",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور": "optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور_باك": "optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor.pack",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور_نومبي": "optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor.numpy",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور_ونباك": "optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor.unpack",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكينج": "optimum.quanto.tensor.weights.awq.packed.AWQPacking",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_اعكس_اوق_وردير": "optimum.quanto.tensor.weights.awq.packed.reverse_awq_order",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_باك": "optimum.quanto.tensor.weights.awq.packed.pack",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_باك_ف_2": "optimum.quanto.tensor.weights.awq.packed.pack_v2",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_ونباك": "optimum.quanto.tensor.weights.awq.packed.unpack",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_ونباك_ف_2": "optimum.quanto.tensor.weights.awq.packed.unpack_v2",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_تينسور": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_تينسور_ديكوانتيز": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsTensor.weight_qbits_tensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_ديكوانتيزير": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsDequantizer",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_ديكوانتيزير_باكوارد": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsDequantizer.backward",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_ديكوانتيزير_فوروارد": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsDequantizer.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_لينير_فونكتيون": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsLinearFunction",
    "وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_لينير_فونكتيون_فوروارد": "optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsLinearFunction.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_باكينج_ونباك_صحيح_32_إلى_وينت_8": "optimum.quanto.tensor.weights.packing.unpack_int32_to_uint8",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور": "optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور_باك": "optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor.pack",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور_نومبي": "optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor.numpy",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور_ونباك": "optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor.unpack",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_ديكوانتيزير": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsDequantizer",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_ديكوانتيزير_باكوارد": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsDequantizer.backward",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_ديكوانتيزير_فوروارد": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsDequantizer.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_لينير_فونكتيون": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsLinearFunction",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_لينير_فونكتيون_فوروارد": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsLinearFunction.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_ويغت_Q_بيتس_تينسور": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmWeightQBitsTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_ويغت_Q_بيتس_تينسور_ديكوانتيز": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmWeightQBitsTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور": "optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmWeightQBitsTensor.weight_qbits_tensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_ريورديرينج_اعكس": "optimum.quanto.tensor.weights.reordering.reverse",
    "وبتيموم_كوانتو_تينسور_ويغتس_ريورديرينج_ريوردير": "optimum.quanto.tensor.weights.reordering.reorder",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_إنشاء": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.create",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_حمّل_فروم_حالة_قاموس": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.load_from_state_dict",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_ساف_إلى_حالة_قاموس": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.save_to_state_dict",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_كوانتيز": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.quantize",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_وبتيميز": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.optimize",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور": "optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.weight_qbits_tensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغتس_Q_بيتس_كوانتيزير": "optimum.quanto.tensor.weights.qbits.WeightsQBitsQuantizer",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغتس_Q_بيتس_كوانتيزير_باكوارد": "optimum.quanto.tensor.weights.qbits.WeightsQBitsQuantizer.backward",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغتس_Q_بيتس_كوانتيزير_فوروارد": "optimum.quanto.tensor.weights.qbits.WeightsQBitsQuantizer.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_إنشاء": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.create",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_حمّل_فروم_حالة_قاموس": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.load_from_state_dict",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_ساف_إلى_حالة_قاموس": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.save_to_state_dict",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_كوانتيز": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.quantize",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_وبتيميز": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.optimize",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_ويغت_قبيتيس_تينسور": "optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.weight_qbytes_tensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_كوانتيزير": "optimum.quanto.tensor.weights.qbytes.WeightQBytesQuantizer",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_كوانتيزير_باكوارد": "optimum.quanto.tensor.weights.qbytes.WeightQBytesQuantizer.backward",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_كوانتيزير_فوروارد": "optimum.quanto.tensor.weights.qbytes.WeightQBytesQuantizer.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_لينير_فونكتيون": "optimum.quanto.tensor.weights.qbytes.WeightQBytesLinearFunction",
    "وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_لينير_فونكتيون_فوروارد": "optimum.quanto.tensor.weights.qbytes.WeightQBytesLinearFunction.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_كوانتيزاتيون_كوانتيز_ويغت": "optimum.quanto.tensor.weights.quantization.quantize_weight",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_تباديل_مارلين_بيرموت": "optimum.quanto.tensor.weights.marlin.permutations.marlin_permute",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_باك": "optimum.quanto.tensor.weights.marlin.int4.packed.pack",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور": "optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور_باك": "optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor.pack",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور_نومبي": "optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor.numpy",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور_ونباك": "optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor.unpack",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_ونباك": "optimum.quanto.tensor.weights.marlin.int4.packed.unpack",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_ديكوانتيزير": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsDequantizer",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_ديكوانتيزير_باكوارد": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsDequantizer.backward",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_ديكوانتيزير_فوروارد": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsDequantizer.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_لينير_فونكتيون": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsLinearFunction",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_لينير_فونكتيون_فوروارد": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsLinearFunction.forward",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_صحيح_4_ويغت_Q_بيتس_تينسور": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinInt4WeightQBitsTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_صحيح_4_ويغت_Q_بيتس_تينسور_ديكوانتيز": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinInt4WeightQBitsTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_صحيح_4_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور": "optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinInt4WeightQBitsTensor.weight_qbits_tensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_باك_فب_8_اس_صحيح_32": "optimum.quanto.tensor.weights.marlin.fp8.packed.pack_fp8_as_int32",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_جلب_رو_بيرموتاتيون": "optimum.quanto.tensor.weights.marlin.fp8.packed.get_row_permutation",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_جلب_سكال_بيرمس": "optimum.quanto.tensor.weights.marlin.fp8.packed.get_scale_perms",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_جلب_كولومن_بيرموتاتيون": "optimum.quanto.tensor.weights.marlin.fp8.packed.get_column_permutation",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_مارلين_F_8_باكيد_تينسور": "optimum.quanto.tensor.weights.marlin.fp8.packed.MarlinF8PackedTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_مارلين_F_8_باكيد_تينسور_باك": "optimum.quanto.tensor.weights.marlin.fp8.packed.MarlinF8PackedTensor.pack",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_مارلين_F_8_باكيد_تينسور_ونباك": "optimum.quanto.tensor.weights.marlin.fp8.packed.MarlinF8PackedTensor.unpack",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_ونباك_صحيح_32_إلى_فب_8": "optimum.quanto.tensor.weights.marlin.fp8.packed.unpack_int32_to_fp8",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_تينسور": "optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesTensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_تينسور_ديكوانتيز": "optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesTensor.dequantize",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_تينسور_ويغت_قبيتيس_تينسور": "optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesTensor.weight_qbytes_tensor",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_لينير_فونكتيون": "optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesLinearFunction",
    "وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_لينير_فونكتيون_فوروارد": "optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesLinearFunction.forward",
    "وبتيموم_كوانتو_كاليبرات_ابسماكس_سكال": "optimum.quanto.calibrate.absmax_scale",
    "وبتيموم_كوانتو_كاليبرات_كاليبراتيون": "optimum.quanto.calibrate.Calibration",
    "وبتيموم_كوانتو_كاليبرات_كاليبراتيون_تاج_اوتبوتس": "optimum.quanto.calibrate.Calibration.tag_outputs",
    "وبتيموم_كوانتو_كاليبرات_كاليبراتيون_كاليبرات_اوتبوت": "optimum.quanto.calibrate.Calibration.calibrate_output",
    "وبتيموم_كوانتو_كاليبرات_كاليبراتيون_كاليبرات_ينبوت": "optimum.quanto.calibrate.Calibration.calibrate_input",
    "وبتيموم_كوانتو_ليبراري_قبيتيس_م_قبيتيس_صحيح_8_باك_م": "optimum.quanto.library.qbytes_mm.qbytes_int8pack_mm",
    "وبتيموم_كوانتو_ليبراري_قبيتيس_م_قبيتيس_صحيح_م": "optimum.quanto.library.qbytes_mm.qbytes_int_mm",
    "وبتيموم_كوانتو_ليبراري_قبيتيس_م_قبيتيس_م": "optimum.quanto.library.qbytes_mm.qbytes_mm",
    "وبتيموم_كوانتو_ليبراري_يكستينسيونس_كودا_جلب_أقصى_كودا_ارتش": "optimum.quanto.library.extensions.cuda.get_max_cuda_arch",
    "وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_جلب_يكستينسيون": "optimum.quanto.library.extensions.extension.get_extension",
    "وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_ريجيستير_يكستينسيون": "optimum.quanto.library.extensions.extension.register_extension",
    "وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_هل_يكستينسيون_افيلابل": "optimum.quanto.library.extensions.extension.is_extension_available",
    "وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_يكستينسيون": "optimum.quanto.library.extensions.extension.Extension",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل": "optimum.quanto.models.transformers_models.QuantizedTransformersModel",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_فروم_بريترينيد": "optimum.quanto.models.transformers_models.QuantizedTransformersModel.from_pretrained",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_فوروارد": "optimum.quanto.models.transformers_models.QuantizedTransformersModel.forward",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_كوانتيز": "optimum.quanto.models.transformers_models.QuantizedTransformersModel.quantize",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_موديل_فور_كاوسال_LM": "optimum.quanto.models.transformers_models.QuantizedModelForCausalLM",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_بيكس_ارت_ترانسفورمير_2_D_موديل": "optimum.quanto.models.diffusers_models.QuantizedPixArtTransformer2DModel",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل": "optimum.quanto.models.diffusers_models.QuantizedDiffusersModel",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_فروم_بريترينيد": "optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.from_pretrained",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_فوروارد": "optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.forward",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_كوانتيز": "optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.quantize",
    "وبتيموم_كوانتو_موديلس_شاريد_قاموس_شارديد_حالة_قاموس": "optimum.quanto.models.shared_dict.ShardedStateDict",
    "وبتيموم_كوانتو_موديلس_شاريد_قاموس_شارديد_حالة_قاموس_مفاتيح": "optimum.quanto.models.shared_dict.ShardedStateDict.keys",
    "وبتيموم_كوانتو_موديلس_هل_ترانسفورميرس_افيلابل": "optimum.quanto.models.is_transformers_available",
    "وبتيموم_كوانتو_موديلس_هل_ديفوسيرس_افيلابل": "optimum.quanto.models.is_diffusers_available",
    "وبتيموم_كوانتو_ن_قكونف_2_د_Q_كونف_2_د": "optimum.quanto.nn.qconv2d.QConv2d",
    "وبتيموم_كوانتو_ن_قكونف_2_د_Q_كونف_2_د_فوروارد": "optimum.quanto.nn.qconv2d.QConv2d.forward",
    "وبتيموم_كوانتو_ن_قكونف_2_د_Q_كونف_2_د_قكريت": "optimum.quanto.nn.qconv2d.QConv2d.qcreate",
    "وبتيموم_كوانتو_ن_قليرنورم_Q_لير_نورم": "optimum.quanto.nn.qlayernorm.QLayerNorm",
    "وبتيموم_كوانتو_ن_قليرنورم_Q_لير_نورم_فوروارد": "optimum.quanto.nn.qlayernorm.QLayerNorm.forward",
    "وبتيموم_كوانتو_ن_قليرنورم_Q_لير_نورم_قكريت": "optimum.quanto.nn.qlayernorm.QLayerNorm.qcreate",
    "وبتيموم_كوانتو_ن_قلينير_Q_لينير": "optimum.quanto.nn.qlinear.QLinear",
    "وبتيموم_كوانتو_ن_قلينير_Q_لينير_فوروارد": "optimum.quanto.nn.qlinear.QLinear.forward",
    "وبتيموم_كوانتو_ن_قلينير_Q_لينير_قكريت": "optimum.quanto.nn.qlinear.QLinear.qcreate",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين": "optimum.quanto.nn.qmodule.QModuleMixin",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_ديسابل_اوتبوت_كوانتيزاتيون": "optimum.quanto.nn.qmodule.QModuleMixin.disable_output_quantization",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_فروم_مودول": "optimum.quanto.nn.qmodule.QModuleMixin.from_module",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_فريز": "optimum.quanto.nn.qmodule.QModuleMixin.freeze",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_قفوروارد": "optimum.quanto.nn.qmodule.QModuleMixin.qforward",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_قكريت": "optimum.quanto.nn.qmodule.QModuleMixin.qcreate",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_كوانتيز_اوتبوت": "optimum.quanto.nn.qmodule.QModuleMixin.quantize_output",
    "وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_كوانتيز_ينبوت": "optimum.quanto.nn.qmodule.QModuleMixin.quantize_input",
    "وبتيموم_كوانتو_ن_قمودول_ريجيستير_قمودول": "optimum.quanto.nn.qmodule.register_qmodule",
    "وبتيموم_كوانتو_ن_قمودول_كوانتيز_مودول": "optimum.quanto.nn.qmodule.quantize_module",
}

OPTIMUM_QUANTO_CONSTS = {
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_SAFE_ويغتس_INDEX_NAME": "optimum.quanto.models.transformers_models.SAFE_WEIGHTS_INDEX_NAME",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_SAFE_ويغتس_NAME": "optimum.quanto.models.transformers_models.SAFE_WEIGHTS_NAME",
    "وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_BASE_NAME": "optimum.quanto.models.transformers_models.QuantizedTransformersModel.BASE_NAME",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_SAFE_ويغتس_INDEX_NAME": "optimum.quanto.models.diffusers_models.SAFE_WEIGHTS_INDEX_NAME",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_إعداد_NAME": "optimum.quanto.models.diffusers_models.CONFIG_NAME",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_سافيتينسورس_ويغتس_NAME": "optimum.quanto.models.diffusers_models.SAFETENSORS_WEIGHTS_NAME",
    "وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_BASE_NAME": "optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.BASE_NAME",
}

IMPORT_MODULES = ['optimum', 'optimum.quanto.calibrate', 'optimum.quanto.library.extensions.cuda', 'optimum.quanto.library.extensions.extension', 'optimum.quanto.library.qbytes_mm', 'optimum.quanto.models', 'optimum.quanto.models.diffusers_models', 'optimum.quanto.models.shared_dict', 'optimum.quanto.models.transformers_models', 'optimum.quanto.nn.qconv2d', 'optimum.quanto.nn.qlayernorm', 'optimum.quanto.nn.qlinear', 'optimum.quanto.nn.qmodule', 'optimum.quanto.quantize', 'optimum.quanto.tensor.activations.qbytes', 'optimum.quanto.tensor.activations.qbytes_ops', 'optimum.quanto.tensor.activations.quantization', 'optimum.quanto.tensor.core', 'optimum.quanto.tensor.function', 'optimum.quanto.tensor.grouped', 'optimum.quanto.tensor.optimizers.absmax_optimizer', 'optimum.quanto.tensor.optimizers.affine_optimizer', 'optimum.quanto.tensor.optimizers.hqq_optimizer', 'optimum.quanto.tensor.optimizers.max_optimizer', 'optimum.quanto.tensor.optimizers.optimizer', 'optimum.quanto.tensor.optimizers.symmetric_optimizer', 'optimum.quanto.tensor.packed', 'optimum.quanto.tensor.qbits', 'optimum.quanto.tensor.qbytes', 'optimum.quanto.tensor.qtensor', 'optimum.quanto.tensor.qtype', 'optimum.quanto.tensor.weights.awq.packed', 'optimum.quanto.tensor.weights.awq.qbits', 'optimum.quanto.tensor.weights.marlin.fp8.packed', 'optimum.quanto.tensor.weights.marlin.fp8.qbits', 'optimum.quanto.tensor.weights.marlin.int4.packed', 'optimum.quanto.tensor.weights.marlin.int4.qbits', 'optimum.quanto.tensor.weights.marlin.permutations', 'optimum.quanto.tensor.weights.packing', 'optimum.quanto.tensor.weights.qbits', 'optimum.quanto.tensor.weights.qbytes', 'optimum.quanto.tensor.weights.quantization', 'optimum.quanto.tensor.weights.reordering', 'optimum.quanto.tensor.weights.tinygemm.packed', 'optimum.quanto.tensor.weights.tinygemm.qbits']
IMPORT_CHECK = r"(?<![\w.])(?:optimum)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

OPTIMUM_QUANTO_HELP = [
    "# optimum_quanto - مكتبة optimum للغة APL",
]

_OPTIMUM_QUANTO_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _optimum_quanto_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in OPTIMUM_QUANTO_CONSTS:
        return OPTIMUM_QUANTO_CONSTS[word]
    if word in OPTIMUM_QUANTO_FUNCS:
        return OPTIMUM_QUANTO_FUNCS[word] + (open_paren or "")
    return match.group(0)


def OPTIMUM_QUANTO_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _OPTIMUM_QUANTO_TOKEN.sub(_optimum_quanto_replace, text)
