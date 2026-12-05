# مكتبة optimum_quanto للغة APL

مكتبة optimum للغة APL. كلمات عربية للغة APL تلف حزمة Python الحقيقية `optimum`.

## التثبيت

```
عمار مكتبة تحميل optimum_quanto
```

أو من داخل مشروعك:

```apl
استورد optimum
```

## الاستخدام

المكتبة بتلف حزمة Python اسمها `optimum`، فلازم تكون متسطبة:

```
pip install optimum-quanto
```

## الكلمات اللي بتضيفها

**183 عنصراً عربياً** (الدوال: 176، الثوابت: 7).

| الكلمة | تقابل في Python | النوع |
|---|---|---|
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_تينسور` | `optimum.quanto.tensor.activations.qbytes.ActivationQBytesTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_تينسور_كوانتيز` | `optimum.quanto.tensor.activations.qbytes.ActivationQBytesTensor.quantize` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_كوانتيزير` | `optimum.quanto.tensor.activations.qbytes.ActivationQBytesQuantizer` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_كوانتيزير_باكوارد` | `optimum.quanto.tensor.activations.qbytes.ActivationQBytesQuantizer.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_اكتيفاتيون_Q_بايتات_كوانتيزير_فوروارد` | `optimum.quanto.tensor.activations.qbytes.ActivationQBytesQuantizer.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_جلب_قبيتيستينسور_وب_ديسباتش` | `optimum.quanto.tensor.activations.qbytes_ops.get_qbytestensor_op_dispatch` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_ريجيستير_قبيتيستينسور_وب` | `optimum.quanto.tensor.activations.qbytes_ops.register_qbytestensor_op` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_كانوت_م` | `optimum.quanto.tensor.activations.qbytes_ops.cannot_mm` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_قبيتيس_وبس_هل_سكالار` | `optimum.quanto.tensor.activations.qbytes_ops.is_scalar` | دالة |
| `وبتيموم_كوانتو_تينسور_اكتيفاتيونس_كوانتيزاتيون_كوانتيز_اكتيفاتيون` | `optimum.quanto.tensor.activations.quantization.quantize_activation` | دالة |
| `وبتيموم_كوانتو_تينسور_باكيد_باك_ويغتس` | `optimum.quanto.tensor.packed.pack_weights` | دالة |
| `وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور` | `optimum.quanto.tensor.packed.PackedTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_باك` | `optimum.quanto.tensor.packed.PackedTensor.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_حمّل_فروم_حالة_قاموس` | `optimum.quanto.tensor.packed.PackedTensor.load_from_state_dict` | دالة |
| `وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_نومبي` | `optimum.quanto.tensor.packed.PackedTensor.numpy` | دالة |
| `وبتيموم_كوانتو_تينسور_باكيد_باكيد_تينسور_ونباك` | `optimum.quanto.tensor.packed.PackedTensor.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_فونكتيون_كوانتيزيد_لينير_فونكتيون` | `optimum.quanto.tensor.function.QuantizedLinearFunction` | دالة |
| `وبتيموم_كوانتو_تينسور_فونكتيون_كوانتيزيد_لينير_فونكتيون_باكوارد` | `optimum.quanto.tensor.function.QuantizedLinearFunction.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_فونكتيون_كوانتيزيد_لينير_فونكتيون_فوروارد` | `optimum.quanto.tensor.function.QuantizedLinearFunction.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_قبيتس_Q_بيتس_تينسور` | `optimum.quanto.tensor.qbits.QBitsTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_قبيتس_Q_بيتس_تينسور_ديكوانتيز` | `optimum.quanto.tensor.qbits.QBitsTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_قبيتيس_Q_بايتات_تينسور` | `optimum.quanto.tensor.qbytes.QBytesTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_قبيتيس_Q_بايتات_تينسور_ديكوانتيز` | `optimum.quanto.tensor.qbytes.QBytesTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور` | `optimum.quanto.tensor.qtensor.QTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_ديكوانتيز` | `optimum.quanto.tensor.qtensor.QTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_ساف_إلى_حالة_قاموس` | `optimum.quanto.tensor.qtensor.QTensor.save_to_state_dict` | دالة |
| `وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_نومبي` | `optimum.quanto.tensor.qtensor.QTensor.numpy` | دالة |
| `وبتيموم_كوانتو_تينسور_قتينسور_Q_تينسور_يكوال` | `optimum.quanto.tensor.qtensor.QTensor.equal` | دالة |
| `وبتيموم_كوانتو_تينسور_قتينسور_قفالباك` | `optimum.quanto.tensor.qtensor.qfallback` | دالة |
| `وبتيموم_كوانتو_تينسور_كور_اكسيس_إلى_ديم` | `optimum.quanto.tensor.core.axis_to_dim` | دالة |
| `وبتيموم_كوانتو_تينسور_كور_دتيب_معلومات` | `optimum.quanto.tensor.core.dtype_info` | دالة |
| `وبتيموم_كوانتو_تينسور_مجمّع_جمّع` | `optimum.quanto.tensor.grouped.group` | دالة |
| `وبتيموم_كوانتو_تينسور_مجمّع_مجمّع_شاب` | `optimum.quanto.tensor.grouped.grouped_shape` | دالة |
| `وبتيموم_كوانتو_تينسور_مجمّع_ونجراوب` | `optimum.quanto.tensor.grouped.ungroup` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_أقصى_وبتيميزير_أقصى_وبتيميزير` | `optimum.quanto.tensor.optimizers.max_optimizer.MaxOptimizer` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_أقصى_وبتيميزير_أقصى_وبتيميزير_وبتيميز` | `optimum.quanto.tensor.optimizers.max_optimizer.MaxOptimizer.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_ابسماكس_وبتيميزير_ابسماكس_وبتيميزير` | `optimum.quanto.tensor.optimizers.absmax_optimizer.AbsmaxOptimizer` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_ابسماكس_وبتيميزير_ابسماكس_وبتيميزير_وبتيميز` | `optimum.quanto.tensor.optimizers.absmax_optimizer.AbsmaxOptimizer.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_افين_وبتيميزير_افين_وبتيميزير` | `optimum.quanto.tensor.optimizers.affine_optimizer.AffineOptimizer` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_افين_وبتيميزير_افين_وبتيميزير_وبتيميز` | `optimum.quanto.tensor.optimizers.affine_optimizer.AffineOptimizer.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_متماثل_وبتيميزير_متماثل_وبتيميزير` | `optimum.quanto.tensor.optimizers.symmetric_optimizer.SymmetricOptimizer` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_متماثل_وبتيميزير_متماثل_وبتيميزير_وبتيميز` | `optimum.quanto.tensor.optimizers.symmetric_optimizer.SymmetricOptimizer.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_هق_وبتيميزير_شرينك_لب_وب` | `optimum.quanto.tensor.optimizers.hqq_optimizer.shrink_lp_op` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_هق_وبتيميزير_هق_وبتيميزير` | `optimum.quanto.tensor.optimizers.hqq_optimizer.HqqOptimizer` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_هق_وبتيميزير_هق_وبتيميزير_وبتيميز` | `optimum.quanto.tensor.optimizers.hqq_optimizer.HqqOptimizer.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_وبتيميزيرس_وبتيميزير_وبتيميزير` | `optimum.quanto.tensor.optimizers.optimizer.Optimizer` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور` | `optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور_باك` | `optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور_نومبي` | `optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor.numpy` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكيد_تينسور_ونباك` | `optimum.quanto.tensor.weights.awq.packed.AWQPackedTensor.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_AWQ_باكينج` | `optimum.quanto.tensor.weights.awq.packed.AWQPacking` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_اعكس_اوق_وردير` | `optimum.quanto.tensor.weights.awq.packed.reverse_awq_order` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_باك` | `optimum.quanto.tensor.weights.awq.packed.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_باك_ف_2` | `optimum.quanto.tensor.weights.awq.packed.pack_v2` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_ونباك` | `optimum.quanto.tensor.weights.awq.packed.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_باكيد_ونباك_ف_2` | `optimum.quanto.tensor.weights.awq.packed.unpack_v2` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_تينسور` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_تينسور_ديكوانتيز` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsTensor.weight_qbits_tensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_ديكوانتيزير` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsDequantizer` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_ديكوانتيزير_باكوارد` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsDequantizer.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_ديكوانتيزير_فوروارد` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsDequantizer.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_لينير_فونكتيون` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsLinearFunction` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_اوق_قبيتس_AWQ_ويغت_Q_بيتس_لينير_فونكتيون_فوروارد` | `optimum.quanto.tensor.weights.awq.qbits.AWQWeightQBitsLinearFunction.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_باكينج_ونباك_صحيح_32_إلى_وينت_8` | `optimum.quanto.tensor.weights.packing.unpack_int32_to_uint8` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور` | `optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور_باك` | `optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور_نومبي` | `optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor.numpy` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_باكيد_تيني_جيم_باكيد_تينسور_ونباك` | `optimum.quanto.tensor.weights.tinygemm.packed.TinyGemmPackedTensor.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_ديكوانتيزير` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsDequantizer` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_ديكوانتيزير_باكوارد` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsDequantizer.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_ديكوانتيزير_فوروارد` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsDequantizer.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_لينير_فونكتيون` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsLinearFunction` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_Q_بيتس_لينير_فونكتيون_فوروارد` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmQBitsLinearFunction.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_ويغت_Q_بيتس_تينسور` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmWeightQBitsTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_ويغت_Q_بيتس_تينسور_ديكوانتيز` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmWeightQBitsTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_تينيجيم_قبيتس_تيني_جيم_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور` | `optimum.quanto.tensor.weights.tinygemm.qbits.TinyGemmWeightQBitsTensor.weight_qbits_tensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_ريورديرينج_اعكس` | `optimum.quanto.tensor.weights.reordering.reverse` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_ريورديرينج_ريوردير` | `optimum.quanto.tensor.weights.reordering.reorder` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_إنشاء` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.create` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_حمّل_فروم_حالة_قاموس` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.load_from_state_dict` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_ساف_إلى_حالة_قاموس` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.save_to_state_dict` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_كوانتيز` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.quantize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_وبتيميز` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور` | `optimum.quanto.tensor.weights.qbits.WeightQBitsTensor.weight_qbits_tensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغتس_Q_بيتس_كوانتيزير` | `optimum.quanto.tensor.weights.qbits.WeightsQBitsQuantizer` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغتس_Q_بيتس_كوانتيزير_باكوارد` | `optimum.quanto.tensor.weights.qbits.WeightsQBitsQuantizer.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتس_ويغتس_Q_بيتس_كوانتيزير_فوروارد` | `optimum.quanto.tensor.weights.qbits.WeightsQBitsQuantizer.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_إنشاء` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.create` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_حمّل_فروم_حالة_قاموس` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.load_from_state_dict` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_ساف_إلى_حالة_قاموس` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.save_to_state_dict` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_كوانتيز` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.quantize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_وبتيميز` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.optimize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_تينسور_ويغت_قبيتيس_تينسور` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesTensor.weight_qbytes_tensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_كوانتيزير` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesQuantizer` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_كوانتيزير_باكوارد` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesQuantizer.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_كوانتيزير_فوروارد` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesQuantizer.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_لينير_فونكتيون` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesLinearFunction` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_قبيتيس_ويغت_Q_بايتات_لينير_فونكتيون_فوروارد` | `optimum.quanto.tensor.weights.qbytes.WeightQBytesLinearFunction.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_كوانتيزاتيون_كوانتيز_ويغت` | `optimum.quanto.tensor.weights.quantization.quantize_weight` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_تباديل_مارلين_بيرموت` | `optimum.quanto.tensor.weights.marlin.permutations.marlin_permute` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_باك` | `optimum.quanto.tensor.weights.marlin.int4.packed.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور` | `optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور_باك` | `optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور_نومبي` | `optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor.numpy` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_مارلين_صحيح_4_باكيد_تينسور_ونباك` | `optimum.quanto.tensor.weights.marlin.int4.packed.MarlinInt4PackedTensor.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_باكيد_ونباك` | `optimum.quanto.tensor.weights.marlin.int4.packed.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_ديكوانتيزير` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsDequantizer` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_ديكوانتيزير_باكوارد` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsDequantizer.backward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_ديكوانتيزير_فوروارد` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsDequantizer.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_لينير_فونكتيون` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsLinearFunction` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_Q_بيتس_لينير_فونكتيون_فوروارد` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinQBitsLinearFunction.forward` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_صحيح_4_ويغت_Q_بيتس_تينسور` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinInt4WeightQBitsTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_صحيح_4_ويغت_Q_بيتس_تينسور_ديكوانتيز` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinInt4WeightQBitsTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_صحيح_4_قبيتس_مارلين_صحيح_4_ويغت_Q_بيتس_تينسور_ويغت_قبيتس_تينسور` | `optimum.quanto.tensor.weights.marlin.int4.qbits.MarlinInt4WeightQBitsTensor.weight_qbits_tensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_باك_فب_8_اس_صحيح_32` | `optimum.quanto.tensor.weights.marlin.fp8.packed.pack_fp8_as_int32` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_جلب_رو_بيرموتاتيون` | `optimum.quanto.tensor.weights.marlin.fp8.packed.get_row_permutation` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_جلب_سكال_بيرمس` | `optimum.quanto.tensor.weights.marlin.fp8.packed.get_scale_perms` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_جلب_كولومن_بيرموتاتيون` | `optimum.quanto.tensor.weights.marlin.fp8.packed.get_column_permutation` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_مارلين_F_8_باكيد_تينسور` | `optimum.quanto.tensor.weights.marlin.fp8.packed.MarlinF8PackedTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_مارلين_F_8_باكيد_تينسور_باك` | `optimum.quanto.tensor.weights.marlin.fp8.packed.MarlinF8PackedTensor.pack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_مارلين_F_8_باكيد_تينسور_ونباك` | `optimum.quanto.tensor.weights.marlin.fp8.packed.MarlinF8PackedTensor.unpack` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_باكيد_ونباك_صحيح_32_إلى_فب_8` | `optimum.quanto.tensor.weights.marlin.fp8.packed.unpack_int32_to_fp8` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_تينسور` | `optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesTensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_تينسور_ديكوانتيز` | `optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesTensor.dequantize` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_تينسور_ويغت_قبيتيس_تينسور` | `optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesTensor.weight_qbytes_tensor` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_لينير_فونكتيون` | `optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesLinearFunction` | دالة |
| `وبتيموم_كوانتو_تينسور_ويغتس_مارلين_فب_8_قبيتس_مارلين_F_8_Q_بايتات_لينير_فونكتيون_فوروارد` | `optimum.quanto.tensor.weights.marlin.fp8.qbits.MarlinF8QBytesLinearFunction.forward` | دالة |
| `وبتيموم_كوانتو_كاليبرات_ابسماكس_سكال` | `optimum.quanto.calibrate.absmax_scale` | دالة |
| `وبتيموم_كوانتو_كاليبرات_كاليبراتيون` | `optimum.quanto.calibrate.Calibration` | دالة |
| `وبتيموم_كوانتو_كاليبرات_كاليبراتيون_تاج_اوتبوتس` | `optimum.quanto.calibrate.Calibration.tag_outputs` | دالة |
| `وبتيموم_كوانتو_كاليبرات_كاليبراتيون_كاليبرات_اوتبوت` | `optimum.quanto.calibrate.Calibration.calibrate_output` | دالة |
| `وبتيموم_كوانتو_كاليبرات_كاليبراتيون_كاليبرات_ينبوت` | `optimum.quanto.calibrate.Calibration.calibrate_input` | دالة |
| `وبتيموم_كوانتو_ليبراري_قبيتيس_م_قبيتيس_صحيح_8_باك_م` | `optimum.quanto.library.qbytes_mm.qbytes_int8pack_mm` | دالة |
| `وبتيموم_كوانتو_ليبراري_قبيتيس_م_قبيتيس_صحيح_م` | `optimum.quanto.library.qbytes_mm.qbytes_int_mm` | دالة |
| `وبتيموم_كوانتو_ليبراري_قبيتيس_م_قبيتيس_م` | `optimum.quanto.library.qbytes_mm.qbytes_mm` | دالة |
| `وبتيموم_كوانتو_ليبراري_يكستينسيونس_كودا_جلب_أقصى_كودا_ارتش` | `optimum.quanto.library.extensions.cuda.get_max_cuda_arch` | دالة |
| `وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_جلب_يكستينسيون` | `optimum.quanto.library.extensions.extension.get_extension` | دالة |
| `وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_ريجيستير_يكستينسيون` | `optimum.quanto.library.extensions.extension.register_extension` | دالة |
| `وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_هل_يكستينسيون_افيلابل` | `optimum.quanto.library.extensions.extension.is_extension_available` | دالة |
| `وبتيموم_كوانتو_ليبراري_يكستينسيونس_يكستينسيون_يكستينسيون` | `optimum.quanto.library.extensions.extension.Extension` | دالة |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل` | `optimum.quanto.models.transformers_models.QuantizedTransformersModel` | دالة |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_فروم_بريترينيد` | `optimum.quanto.models.transformers_models.QuantizedTransformersModel.from_pretrained` | دالة |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_فوروارد` | `optimum.quanto.models.transformers_models.QuantizedTransformersModel.forward` | دالة |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_كوانتيز` | `optimum.quanto.models.transformers_models.QuantizedTransformersModel.quantize` | دالة |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_موديل_فور_كاوسال_LM` | `optimum.quanto.models.transformers_models.QuantizedModelForCausalLM` | دالة |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_بيكس_ارت_ترانسفورمير_2_D_موديل` | `optimum.quanto.models.diffusers_models.QuantizedPixArtTransformer2DModel` | دالة |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل` | `optimum.quanto.models.diffusers_models.QuantizedDiffusersModel` | دالة |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_فروم_بريترينيد` | `optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.from_pretrained` | دالة |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_فوروارد` | `optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.forward` | دالة |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_كوانتيز` | `optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.quantize` | دالة |
| `وبتيموم_كوانتو_موديلس_شاريد_قاموس_شارديد_حالة_قاموس` | `optimum.quanto.models.shared_dict.ShardedStateDict` | دالة |
| `وبتيموم_كوانتو_موديلس_شاريد_قاموس_شارديد_حالة_قاموس_مفاتيح` | `optimum.quanto.models.shared_dict.ShardedStateDict.keys` | دالة |
| `وبتيموم_كوانتو_موديلس_هل_ترانسفورميرس_افيلابل` | `optimum.quanto.models.is_transformers_available` | دالة |
| `وبتيموم_كوانتو_موديلس_هل_ديفوسيرس_افيلابل` | `optimum.quanto.models.is_diffusers_available` | دالة |
| `وبتيموم_كوانتو_ن_قكونف_2_د_Q_كونف_2_د` | `optimum.quanto.nn.qconv2d.QConv2d` | دالة |
| `وبتيموم_كوانتو_ن_قكونف_2_د_Q_كونف_2_د_فوروارد` | `optimum.quanto.nn.qconv2d.QConv2d.forward` | دالة |
| `وبتيموم_كوانتو_ن_قكونف_2_د_Q_كونف_2_د_قكريت` | `optimum.quanto.nn.qconv2d.QConv2d.qcreate` | دالة |
| `وبتيموم_كوانتو_ن_قليرنورم_Q_لير_نورم` | `optimum.quanto.nn.qlayernorm.QLayerNorm` | دالة |
| `وبتيموم_كوانتو_ن_قليرنورم_Q_لير_نورم_فوروارد` | `optimum.quanto.nn.qlayernorm.QLayerNorm.forward` | دالة |
| `وبتيموم_كوانتو_ن_قليرنورم_Q_لير_نورم_قكريت` | `optimum.quanto.nn.qlayernorm.QLayerNorm.qcreate` | دالة |
| `وبتيموم_كوانتو_ن_قلينير_Q_لينير` | `optimum.quanto.nn.qlinear.QLinear` | دالة |
| `وبتيموم_كوانتو_ن_قلينير_Q_لينير_فوروارد` | `optimum.quanto.nn.qlinear.QLinear.forward` | دالة |
| `وبتيموم_كوانتو_ن_قلينير_Q_لينير_قكريت` | `optimum.quanto.nn.qlinear.QLinear.qcreate` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين` | `optimum.quanto.nn.qmodule.QModuleMixin` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_ديسابل_اوتبوت_كوانتيزاتيون` | `optimum.quanto.nn.qmodule.QModuleMixin.disable_output_quantization` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_فروم_مودول` | `optimum.quanto.nn.qmodule.QModuleMixin.from_module` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_فريز` | `optimum.quanto.nn.qmodule.QModuleMixin.freeze` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_قفوروارد` | `optimum.quanto.nn.qmodule.QModuleMixin.qforward` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_قكريت` | `optimum.quanto.nn.qmodule.QModuleMixin.qcreate` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_كوانتيز_اوتبوت` | `optimum.quanto.nn.qmodule.QModuleMixin.quantize_output` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_Q_مودول_ميكسين_كوانتيز_ينبوت` | `optimum.quanto.nn.qmodule.QModuleMixin.quantize_input` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_ريجيستير_قمودول` | `optimum.quanto.nn.qmodule.register_qmodule` | دالة |
| `وبتيموم_كوانتو_ن_قمودول_كوانتيز_مودول` | `optimum.quanto.nn.qmodule.quantize_module` | دالة |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_SAFE_ويغتس_INDEX_NAME` | `optimum.quanto.models.transformers_models.SAFE_WEIGHTS_INDEX_NAME` | ثابت |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_SAFE_ويغتس_NAME` | `optimum.quanto.models.transformers_models.SAFE_WEIGHTS_NAME` | ثابت |
| `وبتيموم_كوانتو_موديلس_ترانسفورميرس_موديلس_كوانتيزيد_ترانسفورميرس_موديل_BASE_NAME` | `optimum.quanto.models.transformers_models.QuantizedTransformersModel.BASE_NAME` | ثابت |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_SAFE_ويغتس_INDEX_NAME` | `optimum.quanto.models.diffusers_models.SAFE_WEIGHTS_INDEX_NAME` | ثابت |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_إعداد_NAME` | `optimum.quanto.models.diffusers_models.CONFIG_NAME` | ثابت |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_سافيتينسورس_ويغتس_NAME` | `optimum.quanto.models.diffusers_models.SAFETENSORS_WEIGHTS_NAME` | ثابت |
| `وبتيموم_كوانتو_موديلس_ديفوسيرس_موديلس_كوانتيزيد_ديفوسيرس_موديل_BASE_NAME` | `optimum.quanto.models.diffusers_models.QuantizedDiffusersModel.BASE_NAME` | ثابت |
