from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict
import math

def predict_osmium_change(f):
    v0 = f.get('imbalance', 0.0)
    v1 = f.get('spread', 0.0)
    v2 = f.get('micro_price_diff', 0.0)
    v3 = f.get('momentum_5', 0.0)
    v4 = f.get('volatility_10', 0.0)

    # --- 线性/AR趋势基座预测 ---
    base_p = 0.185957 + (9.354930 * v0) - (0.011251 * v1) - (0.697974 * v2) - (0.129556 * v3) + (0.000766 * v4)

    # --- 随机森林非线性残差预测 ---
    rf_p = 0.0
    if v1 <= 5.5:
        if v2 <= 0.6101:
            rf_p += 3.31743
        else:
            rf_p += 1.30227
    else:
        if v1 <= 9.5:
            if v3 <= -3.75:
                if v2 <= 1.0454:
                    rf_p += 3.28773
                else:
                    if v1 <= 8.5:
                        if v4 <= 2.0646:
                            rf_p += 1.87356
                        else:
                            rf_p += 0.87973
                    else:
                        rf_p += -0.69225
            else:
                if v0 <= 0.0652:
                    if v2 <= -1.0576:
                        if v0 <= -0.5279:
                            rf_p += -0.81479
                        else:
                            rf_p += -1.67846
                    else:
                        if v0 <= -0.1366:
                            rf_p += -2.66143
                        else:
                            rf_p += -3.50204
                else:
                    if v2 <= 2.0385:
                        rf_p += 1.24138
                    else:
                        if v4 <= 1.6902:
                            rf_p += -1.55667
                        else:
                            rf_p += -0.7688
        else:
            if v0 <= -0.5752:
                if v1 <= 12.0:
                    if v0 <= -0.6569:
                        if v0 <= -0.7238:
                            rf_p += 2.2946
                        else:
                            rf_p += 1.51139
                    else:
                        if v3 <= 2.75:
                            rf_p += 0.42344
                        else:
                            rf_p += 1.06085
                else:
                    if v3 <= 3.75:
                        rf_p += -0.05374
                    else:
                        rf_p += 0.32516
            else:
                if v3 <= -2.75:
                    if v1 <= 10.5:
                        if v0 <= 0.5635:
                            rf_p += -0.26343
                        else:
                            rf_p += -1.25576
                    else:
                        if v0 <= 0.4936:
                            rf_p += -0.42818
                        else:
                            rf_p += 0.21659
                else:
                    if v3 <= 4.25:
                        if v2 <= -0.0:
                            rf_p += -0.03671
                        else:
                            rf_p += 0.09182
                    else:
                        if v4 <= 1.66:
                            rf_p += 0.01344
                        else:
                            rf_p += 0.80552
    if v1 <= 5.5:
        if v2 <= 0.8333:
            rf_p += 3.30074
        else:
            rf_p += 0.64594
    else:
        if v1 <= 9.5:
            if v0 <= 0.0238:
                if v0 <= -0.3592:
                    if v1 <= 8.0:
                        if v0 <= -0.4702:
                            rf_p += -0.3571
                        else:
                            rf_p += -1.53072
                    else:
                        rf_p += -2.30321
                else:
                    if v0 <= -0.1909:
                        if v3 <= 4.75:
                            rf_p += -2.66724
                        else:
                            rf_p += -2.30389
                    else:
                        if v2 <= -0.3694:
                            rf_p += -3.40729
                        else:
                            rf_p += -3.85503
            else:
                if v1 <= 8.5:
                    if v0 <= 0.3485:
                        if v2 <= 0.6905:
                            rf_p += 3.70112
                        else:
                            rf_p += 2.60757
                    else:
                        if v4 <= 2.3371:
                            rf_p += 0.91844
                        else:
                            rf_p += 1.9397
                else:
                    if v0 <= 0.5895:
                        if v4 <= 1.8813:
                            rf_p += -0.56298
                        else:
                            rf_p += 0.04844
                    else:
                        if v3 <= -3.25:
                            rf_p += -1.55542
                        else:
                            rf_p += -0.83698
        else:
            if v0 <= -0.6569:
                if v2 <= -4.2696:
                    if v0 <= -0.7362:
                        rf_p += 0.60782
                    else:
                        rf_p += -0.11089
                else:
                    if v0 <= -0.7417:
                        rf_p += 2.50392
                    else:
                        if v4 <= 1.3228:
                            rf_p += 1.85683
                        else:
                            rf_p += 1.3615
            else:
                if v3 <= -2.75:
                    if v4 <= 1.6604:
                        if v0 <= 0.5857:
                            rf_p += -0.20074
                        else:
                            rf_p += -1.13175
                    else:
                        if v2 <= -0.0:
                            rf_p += -1.50034
                        else:
                            rf_p += -0.59527
                else:
                    if v3 <= 3.75:
                        if v0 <= -0.0714:
                            rf_p += -0.16722
                        else:
                            rf_p += 0.02064
                    else:
                        if v2 <= -0.0:
                            rf_p += 0.46667
                        else:
                            rf_p += 1.18585
    if v1 <= 5.5:
        if v0 <= 0.244:
            rf_p += 3.49042
        else:
            rf_p += 0.94912
    else:
        if v0 <= -0.547:
            if v1 <= 12.0:
                if v1 <= 9.5:
                    rf_p += -0.76211
                else:
                    if v0 <= -0.6569:
                        if v0 <= -0.7238:
                            rf_p += 2.09446
                        else:
                            rf_p += 1.36605
                    else:
                        if v3 <= 2.25:
                            rf_p += 0.05644
                        else:
                            rf_p += 1.11575
            else:
                if v3 <= 3.75:
                    rf_p += -0.22409
                else:
                    rf_p += 0.34997
        else:
            if v1 <= 10.5:
                if v3 <= 3.25:
                    if v1 <= 8.5:
                        if v3 <= -3.25:
                            rf_p += 2.10494
                        else:
                            rf_p += -0.98018
                    else:
                        if v0 <= 0.4868:
                            rf_p += 0.06779
                        else:
                            rf_p += -1.07507
                else:
                    if v2 <= -1.0576:
                        if v4 <= 2.0317:
                            rf_p += -0.72741
                        else:
                            rf_p += -1.97044
                    else:
                        if v2 <= -0.4868:
                            rf_p += -2.93304
                        else:
                            rf_p += -3.57196
            else:
                if v3 <= -2.75:
                    if v0 <= 0.55:
                        if v2 <= 4.0714:
                            rf_p += -0.49883
                        else:
                            rf_p += -1.45092
                    else:
                        if v2 <= 4.5:
                            rf_p += 0.35241
                        else:
                            rf_p += -0.3526
                else:
                    if v3 <= 3.75:
                        if v0 <= 0.0714:
                            rf_p += -0.03114
                        else:
                            rf_p += 0.14093
                    else:
                        if v0 <= -0.2113:
                            rf_p += 0.15191
                        else:
                            rf_p += 0.73304
    if v1 <= 5.5:
        if v0 <= 0.3509:
            rf_p += 2.74374
        else:
            rf_p += 0.56753
    else:
        if v0 <= -0.5752:
            if v1 <= 12.0:
                if v2 <= -3.5651:
                    if v1 <= 10.5:
                        rf_p += 1.88492
                    else:
                        rf_p += 1.42365
                else:
                    if v4 <= 1.6381:
                        if v4 <= 1.2366:
                            rf_p += 0.69766
                        else:
                            rf_p += 1.48195
                    else:
                        rf_p += 0.09051
            else:
                if v0 <= -0.7894:
                    rf_p += 0.46662
                else:
                    rf_p += -0.11129
        else:
            if v0 <= -0.0238:
                if v1 <= 9.5:
                    if v2 <= -1.0:
                        if v1 <= 6.5:
                            rf_p += -0.851
                        else:
                            rf_p += -2.04454
                    else:
                        if v2 <= -0.4239:
                            rf_p += -2.72216
                        else:
                            rf_p += -3.48951
                else:
                    if v2 <= -2.5:
                        if v3 <= 0.75:
                            rf_p += -0.26788
                        else:
                            rf_p += 0.11676
                    else:
                        if v3 <= -1.25:
                            rf_p += -1.41204
                        else:
                            rf_p += -0.41912
            else:
                if v1 <= 8.5:
                    if v0 <= 0.424:
                        if v0 <= 0.2679:
                            rf_p += 2.86131
                        else:
                            rf_p += 2.12585
                    else:
                        if v1 <= 7.0:
                            rf_p += 0.65187
                        else:
                            rf_p += 1.54913
                else:
                    if v3 <= -3.25:
                        if v1 <= 11.0:
                            rf_p += -1.02063
                        else:
                            rf_p += -0.46764
                    else:
                        if v3 <= 2.25:
                            rf_p += 0.02657
                        else:
                            rf_p += 0.4363
    if v1 <= 5.5:
        if v2 <= 0.6101:
            rf_p += 3.59018
        else:
            rf_p += 1.10147
    else:
        if v1 <= 9.5:
            if v0 <= 0.0238:
                if v0 <= -0.3485:
                    if v1 <= 8.0:
                        if v2 <= -1.4706:
                            rf_p += -0.60894
                        else:
                            rf_p += -1.50655
                    else:
                        rf_p += -2.33925
                else:
                    if v2 <= -0.3417:
                        if v3 <= 5.25:
                            rf_p += -3.02599
                        else:
                            rf_p += -2.27874
                    else:
                        rf_p += -4.21344
            else:
                if v1 <= 8.5:
                    if v0 <= 0.3022:
                        rf_p += 3.43091
                    else:
                        if v0 <= 0.4606:
                            rf_p += 1.90594
                        else:
                            rf_p += 1.31407
                else:
                    if v2 <= 2.25:
                        if v4 <= 1.5639:
                            rf_p += 0.15678
                        else:
                            rf_p += -0.35916
                    else:
                        if v3 <= -3.25:
                            rf_p += -1.18157
                        else:
                            rf_p += -0.48983
        else:
            if v3 <= -2.75:
                if v2 <= -0.0:
                    if v4 <= 1.8057:
                        rf_p += -0.73731
                    else:
                        rf_p += -1.70174
                else:
                    if v0 <= 0.709:
                        if v0 <= 0.6273:
                            rf_p += -0.43661
                        else:
                            rf_p += 0.02927
                    else:
                        if v2 <= 4.3391:
                            rf_p += -1.82499
                        else:
                            rf_p += -0.3065
            else:
                if v0 <= -0.5147:
                    if v1 <= 12.0:
                        if v2 <= -3.6667:
                            rf_p += 1.70672
                        else:
                            rf_p += 0.72335
                    else:
                        if v3 <= 3.75:
                            rf_p += -0.12289
                        else:
                            rf_p += 0.44545
                else:
                    if v3 <= 3.25:
                        if v2 <= -0.6429:
                            rf_p += -0.19215
                        else:
                            rf_p += 0.03177
                    else:
                        if v2 <= -1.5417:
                            rf_p += 0.21427
                        else:
                            rf_p += 0.6376
    if v1 <= 5.5:
        if v0 <= 0.3717:
            if v0 <= 0.1909:
                rf_p += 3.65916
            else:
                rf_p += 2.25364
        else:
            rf_p += 0.46974
    else:
        if v0 <= -0.5635:
            if v3 <= 5.25:
                if v1 <= 12.0:
                    if v2 <= -3.5651:
                        if v0 <= -0.7417:
                            rf_p += 2.25242
                        else:
                            rf_p += 1.63027
                    else:
                        if v4 <= 1.4554:
                            rf_p += 0.52359
                        else:
                            rf_p += 1.1979
                else:
                    if v4 <= 1.8995:
                        rf_p += 0.44436
                    else:
                        rf_p += -0.35038
            else:
                rf_p += -0.50703
        else:
            if v2 <= -0.0714:
                if v1 <= 9.5:
                    if v0 <= -0.1909:
                        if v0 <= -0.4059:
                            rf_p += -1.36315
                        else:
                            rf_p += -2.26123
                    else:
                        rf_p += -3.37116
                else:
                    if v2 <= -2.1303:
                        if v3 <= -1.25:
                            rf_p += -0.83122
                        else:
                            rf_p += 0.00237
                    else:
                        if v3 <= 0.25:
                            rf_p += -1.06043
                        else:
                            rf_p += -0.38334
            else:
                if v1 <= 8.5:
                    if v0 <= 0.3485:
                        if v4 <= 1.9755:
                            rf_p += 3.08805
                        else:
                            rf_p += 2.32139
                    else:
                        if v2 <= 1.672:
                            rf_p += 1.24655
                        else:
                            rf_p += 1.84054
                else:
                    if v3 <= -2.75:
                        if v0 <= 0.5635:
                            rf_p += -0.40953
                        else:
                            rf_p += -0.9607
                    else:
                        if v3 <= 2.25:
                            rf_p += 0.02388
                        else:
                            rf_p += 0.39943
    if v1 <= 5.5:
        if v2 <= 0.8333:
            if v4 <= 2.0073:
                rf_p += 3.08718
            else:
                rf_p += 2.88657
        else:
            rf_p += 0.71411
    else:
        if v1 <= 9.5:
            if v3 <= -3.75:
                if v1 <= 8.5:
                    if v2 <= 0.75:
                        rf_p += 4.35232
                    else:
                        if v0 <= 0.4202:
                            rf_p += 2.0569
                        else:
                            rf_p += 1.52697
                else:
                    rf_p += -0.66389
            else:
                if v3 <= 1.75:
                    if v2 <= 2.05:
                        rf_p += 0.90542
                    else:
                        if v2 <= 2.4027:
                            rf_p += -1.74349
                        else:
                            rf_p += -1.09531
                else:
                    if v2 <= -1.0:
                        if v4 <= 1.6997:
                            rf_p += -0.7823
                        else:
                            rf_p += -1.65314
                    else:
                        if v0 <= -0.1208:
                            rf_p += -2.83394
                        else:
                            rf_p += -3.73418
        else:
            if v3 <= -2.75:
                if v0 <= 0.709:
                    if v3 <= -3.75:
                        if v2 <= 3.3589:
                            rf_p += -0.71844
                        else:
                            rf_p += 0.19361
                    else:
                        if v4 <= 2.1541:
                            rf_p += -0.40296
                        else:
                            rf_p += 0.25336
                else:
                    if v4 <= 1.9864:
                        rf_p += -0.88103
                    else:
                        rf_p += -1.54279
            else:
                if v0 <= -0.5147:
                    if v1 <= 12.0:
                        if v0 <= -0.6569:
                            rf_p += 1.59246
                        else:
                            rf_p += 0.68393
                    else:
                        if v3 <= 3.75:
                            rf_p += -0.20964
                        else:
                            rf_p += 0.44236
                else:
                    if v3 <= 4.25:
                        if v2 <= -0.0:
                            rf_p += -0.00063
                        else:
                            rf_p += 0.1353
                    else:
                        if v0 <= -0.1716:
                            rf_p += 0.26176
                        else:
                            rf_p += 0.84207
    if v1 <= 5.5:
        if v0 <= 0.3485:
            rf_p += 2.9552
        else:
            rf_p += 0.3626
    else:
        if v1 <= 9.5:
            if v0 <= 0.0238:
                if v0 <= -0.3188:
                    if v1 <= 6.5:
                        rf_p += -0.44561
                    else:
                        if v0 <= -0.4686:
                            rf_p += -1.63246
                        else:
                            rf_p += -2.40182
                else:
                    if v2 <= -0.4099:
                        if v1 <= 6.5:
                            rf_p += -2.53731
                        else:
                            rf_p += -2.92336
                    else:
                        rf_p += -3.68118
            else:
                if v1 <= 8.5:
                    if v2 <= 0.8038:
                        rf_p += 3.64761
                    else:
                        if v2 <= 1.6176:
                            rf_p += 1.23052
                        else:
                            rf_p += 1.75889
                else:
                    if v2 <= 2.25:
                        if v4 <= 1.6011:
                            rf_p += 0.08193
                        else:
                            rf_p += -0.09121
                    else:
                        if v4 <= 2.095:
                            rf_p += -1.41492
                        else:
                            rf_p += -0.61501
        else:
            if v3 <= 2.75:
                if v3 <= -2.75:
                    if v2 <= 2.8264:
                        if v1 <= 12.5:
                            rf_p += 0.15128
                        else:
                            rf_p += -0.41738
                    else:
                        if v1 <= 11.0:
                            rf_p += -1.19841
                        else:
                            rf_p += -0.37856
                else:
                    if v0 <= -0.6569:
                        if v2 <= -3.8761:
                            rf_p += -0.06554
                        else:
                            rf_p += 1.68371
                    else:
                        if v0 <= 0.0714:
                            rf_p += -0.00977
                        else:
                            rf_p += 0.15741
            else:
                if v0 <= -0.4702:
                    if v2 <= -4.5522:
                        if v0 <= -0.7775:
                            rf_p += 0.53354
                        else:
                            rf_p += 0.02879
                    else:
                        if v2 <= -3.6667:
                            rf_p += 1.70757
                        else:
                            rf_p += 0.85159
                else:
                    if v2 <= -1.5417:
                        if v3 <= 4.25:
                            rf_p += -0.12332
                        else:
                            rf_p += 0.40825
                    else:
                        if v1 <= 16.5:
                            rf_p += 0.55277
                        else:
                            rf_p += 1.10965
    if v1 <= 5.5:
        if v2 <= 0.8333:
            rf_p += 3.23785
        else:
            rf_p += 0.5452
    else:
        if v1 <= 9.5:
            if v3 <= 0.75:
                if v1 <= 8.5:
                    if v2 <= 0.75:
                        rf_p += 3.41439
                    else:
                        if v0 <= 0.4575:
                            rf_p += 2.11642
                        else:
                            rf_p += 1.24585
                else:
                    if v0 <= 0.5147:
                        if v4 <= 1.5219:
                            rf_p += 0.16248
                        else:
                            rf_p += -0.55673
                    else:
                        if v4 <= 1.4147:
                            rf_p += -1.72767
                        else:
                            rf_p += -0.97274
            else:
                if v0 <= -0.3592:
                    if v1 <= 8.0:
                        if v0 <= -0.4556:
                            rf_p += -0.86427
                        else:
                            rf_p += -1.45118
                    else:
                        rf_p += -2.15946
                else:
                    if v0 <= -0.1208:
                        if v1 <= 6.5:
                            rf_p += -2.29025
                        else:
                            rf_p += -3.15713
                    else:
                        rf_p += -3.56128
        else:
            if v0 <= -0.5635:
                if v1 <= 12.0:
                    if v0 <= -0.6795:
                        if v2 <= -3.8761:
                            rf_p += 1.20059
                        else:
                            rf_p += 2.07572
                    else:
                        if v1 <= 10.5:
                            rf_p += 1.27625
                        else:
                            rf_p += 0.56129
                else:
                    if v3 <= 3.75:
                        rf_p += -0.27094
                    else:
                        rf_p += 0.16593
            else:
                if v3 <= -2.75:
                    if v1 <= 10.5:
                        if v2 <= 2.8175:
                            rf_p += -0.17369
                        else:
                            rf_p += -1.39916
                    else:
                        if v0 <= 0.4936:
                            rf_p += -0.50559
                        else:
                            rf_p += 0.06823
                else:
                    if v3 <= 3.75:
                        if v2 <= -0.6429:
                            rf_p += -0.15656
                        else:
                            rf_p += 0.02791
                    else:
                        if v4 <= 1.6931:
                            rf_p += 0.12219
                        else:
                            rf_p += 0.68332
    if v1 <= 5.5:
        if v0 <= 0.3485:
            if v4 <= 2.0173:
                rf_p += 3.06931
            else:
                rf_p += 2.78224
        else:
            rf_p += 0.39173
    else:
        if v1 <= 9.5:
            if v2 <= 0.0714:
                if v0 <= -0.1909:
                    if v0 <= -0.3592:
                        if v1 <= 8.0:
                            rf_p += -1.30441
                        else:
                            rf_p += -2.17871
                    else:
                        if v4 <= 2.0756:
                            rf_p += -1.83968
                        else:
                            rf_p += -2.70156
                else:
                    if v4 <= 1.8915:
                        rf_p += -3.60295
                    else:
                        rf_p += -2.99358
            else:
                if v1 <= 8.5:
                    if v2 <= 0.8038:
                        rf_p += 3.44635
                    else:
                        if v3 <= -5.25:
                            rf_p += 1.20764
                        else:
                            rf_p += 1.98465
                else:
                    if v2 <= 2.25:
                        if v4 <= 1.5298:
                            rf_p += 0.37902
                        else:
                            rf_p += -0.22746
                    else:
                        if v4 <= 1.4147:
                            rf_p += -1.60188
                        else:
                            rf_p += -1.04539
        else:
            if v0 <= -0.5147:
                if v1 <= 12.0:
                    if v0 <= -0.6569:
                        if v0 <= -0.7238:
                            rf_p += 2.1086
                        else:
                            rf_p += 1.33449
                    else:
                        if v3 <= 2.75:
                            rf_p += 0.23552
                        else:
                            rf_p += 1.04062
                else:
                    if v2 <= -5.221:
                        rf_p += 0.65924
                    else:
                        if v0 <= -0.7238:
                            rf_p += 0.00641
                        else:
                            rf_p += -0.29089
            else:
                if v3 <= -2.75:
                    if v4 <= 1.9628:
                        if v3 <= -5.25:
                            rf_p += -1.07973
                        else:
                            rf_p += -0.30069
                    else:
                        if v3 <= -3.75:
                            rf_p += -1.12078
                        else:
                            rf_p += -0.46023
                else:
                    if v3 <= 3.75:
                        if v2 <= -0.0:
                            rf_p += -0.02758
                        else:
                            rf_p += 0.17184
                    else:
                        if v4 <= 1.6737:
                            rf_p += 0.07656
                        else:
                            rf_p += 0.75681
    if v1 <= 5.5:
        if v2 <= 0.5:
            rf_p += 3.6748
        else:
            rf_p += 1.47109
    else:
        if v1 <= 9.5:
            if v3 <= 1.75:
                if v1 <= 8.5:
                    if v2 <= 1.0454:
                        rf_p += 2.78658
                    else:
                        if v4 <= 2.2559:
                            rf_p += 1.0192
                        else:
                            rf_p += 1.6932
                else:
                    if v2 <= 2.25:
                        if v4 <= 1.4967:
                            rf_p += 0.07224
                        else:
                            rf_p += -0.22682
                    else:
                        if v4 <= 1.6783:
                            rf_p += -1.40566
                        else:
                            rf_p += -0.5993
            else:
                if v0 <= -0.3188:
                    if v0 <= -0.5279:
                        rf_p += -0.73083
                    else:
                        if v4 <= 1.9696:
                            rf_p += -1.4684
                        else:
                            rf_p += -2.137
                else:
                    if v0 <= -0.1909:
                        if v4 <= 1.8276:
                            rf_p += -2.55594
                        else:
                            rf_p += -2.93322
                    else:
                        if v4 <= 1.8915:
                            rf_p += -3.42009
                        else:
                            rf_p += -2.85592
        else:
            if v0 <= -0.547:
                if v1 <= 12.0:
                    if v0 <= -0.7238:
                        if v2 <= -3.7868:
                            rf_p += 1.76811
                        else:
                            rf_p += 2.46029
                    else:
                        if v4 <= 1.537:
                            rf_p += 0.9364
                        else:
                            rf_p += 1.67737
                else:
                    if v2 <= -4.9853:
                        rf_p += 0.3929
                    else:
                        rf_p += -0.07404
            else:
                if v3 <= -2.75:
                    if v3 <= -5.25:
                        if v4 <= 1.7908:
                            rf_p += -1.29398
                        else:
                            rf_p += -0.76077
                    else:
                        if v2 <= 3.8571:
                            rf_p += -0.44163
                        else:
                            rf_p += -0.06984
                else:
                    if v3 <= 3.25:
                        if v2 <= -0.0:
                            rf_p += -0.03406
                        else:
                            rf_p += 0.13779
                    else:
                        if v2 <= -1.5417:
                            rf_p += 0.08543
                        else:
                            rf_p += 0.62905
    if v1 <= 5.5:
        if v2 <= 0.6699:
            rf_p += 3.37179
        else:
            rf_p += 0.9699
    else:
        if v0 <= -0.5635:
            if v1 <= 12.0:
                if v2 <= -3.5651:
                    if v1 <= 10.5:
                        rf_p += 2.16182
                    else:
                        if v4 <= 1.2937:
                            rf_p += 1.55089
                        else:
                            rf_p += 1.38368
                else:
                    if v4 <= 1.6351:
                        if v4 <= 1.2693:
                            rf_p += 0.75427
                        else:
                            rf_p += 1.56011
                    else:
                        rf_p += 0.32388
            else:
                if v3 <= 3.75:
                    rf_p += -0.21834
                else:
                    rf_p += 0.2543
        else:
            if v2 <= -0.0714:
                if v1 <= 9.5:
                    if v2 <= -1.0:
                        if v1 <= 6.5:
                            rf_p += -0.88397
                        else:
                            rf_p += -2.00796
                    else:
                        if v0 <= -0.1909:
                            rf_p += -2.46908
                        else:
                            rf_p += -3.39765
                else:
                    if v2 <= -2.3238:
                        if v3 <= -0.75:
                            rf_p += -0.6575
                        else:
                            rf_p += 0.04743
                    else:
                        if v3 <= 0.75:
                            rf_p += -0.80762
                        else:
                            rf_p += -0.36403
            else:
                if v1 <= 8.5:
                    if v1 <= 6.5:
                        if v0 <= 0.3188:
                            rf_p += 2.46852
                        else:
                            rf_p += 1.27066
                    else:
                        rf_p += 1.01257
                else:
                    if v3 <= -2.75:
                        if v0 <= 0.709:
                            rf_p += -0.38793
                        else:
                            rf_p += -1.27431
                    else:
                        if v3 <= 3.75:
                            rf_p += 0.02742
                        else:
                            rf_p += 0.7624
    if v1 <= 5.5:
        if v0 <= 0.3717:
            if v2 <= 0.5:
                rf_p += 3.29366
            else:
                rf_p += 2.36076
        else:
            rf_p += 0.29106
    else:
        if v0 <= -0.5635:
            if v1 <= 12.0:
                if v2 <= -3.4495:
                    if v1 <= 10.5:
                        if v0 <= -0.7417:
                            rf_p += 2.28739
                        else:
                            rf_p += 2.0176
                    else:
                        if v4 <= 1.2719:
                            rf_p += 1.79011
                        else:
                            rf_p += 1.28217
                else:
                    if v3 <= 4.25:
                        if v4 <= 1.2472:
                            rf_p += 0.75851
                        else:
                            rf_p += 1.13137
                    else:
                        rf_p += 0.11557
            else:
                if v3 <= 3.75:
                    rf_p += -0.31182
                else:
                    rf_p += 0.37393
        else:
            if v0 <= -0.0238:
                if v1 <= 9.5:
                    if v2 <= -1.0:
                        if v1 <= 6.5:
                            rf_p += -1.19565
                        else:
                            rf_p += -1.90336
                    else:
                        if v2 <= -0.3901:
                            rf_p += -2.84145
                        else:
                            rf_p += -3.83026
                else:
                    if v0 <= -0.2922:
                        if v3 <= -1.25:
                            rf_p += -0.70931
                        else:
                            rf_p += 0.03465
                    else:
                        if v3 <= 0.25:
                            rf_p += -0.91166
                        else:
                            rf_p += -0.26889
            else:
                if v1 <= 8.5:
                    if v0 <= 0.4059:
                        if v2 <= 0.75:
                            rf_p += 3.28141
                        else:
                            rf_p += 2.5182
                    else:
                        if v4 <= 2.3526:
                            rf_p += 1.32285
                        else:
                            rf_p += 1.97782
                else:
                    if v3 <= -2.75:
                        if v0 <= 0.7048:
                            rf_p += -0.42899
                        else:
                            rf_p += -1.05603
                    else:
                        if v3 <= 2.25:
                            rf_p += 0.03171
                        else:
                            rf_p += 0.45107
    if v0 <= -0.6609:
        if v2 <= -4.2696:
            if v4 <= 1.9469:
                rf_p += 0.19373
            else:
                rf_p += -0.4541
        else:
            if v0 <= -0.7417:
                rf_p += 2.07018
            else:
                if v4 <= 1.3254:
                    rf_p += 1.86989
                else:
                    rf_p += 1.36829
    else:
        if v0 <= -0.0238:
            if v1 <= 9.5:
                if v2 <= -0.9378:
                    if v0 <= -0.5279:
                        rf_p += -0.81771
                    else:
                        if v2 <= -1.5278:
                            rf_p += -2.95817
                        else:
                            rf_p += -1.52265
                else:
                    if v0 <= -0.1623:
                        if v0 <= -0.244:
                            rf_p += -3.02466
                        else:
                            rf_p += -2.50376
                    else:
                        rf_p += -3.37298
            else:
                if v2 <= -2.4773:
                    if v0 <= -0.4027:
                        if v3 <= 3.75:
                            rf_p += 0.17768
                        else:
                            rf_p += 1.14445
                    else:
                        if v2 <= -2.6776:
                            rf_p += -0.17943
                        else:
                            rf_p += 0.32989
                else:
                    if v3 <= -1.25:
                        rf_p += -1.57889
                    else:
                        if v3 <= 0.75:
                            rf_p += -0.64835
                        else:
                            rf_p += -0.3745
        else:
            if v1 <= 8.5:
                if v0 <= 0.424:
                    if v0 <= 0.2198:
                        if v3 <= -4.75:
                            rf_p += 3.72495
                        else:
                            rf_p += 2.48793
                    else:
                        if v3 <= -5.25:
                            rf_p += 1.7441
                        else:
                            rf_p += 2.72631
                else:
                    if v2 <= 1.6274:
                        rf_p += 0.27629
                    else:
                        rf_p += 1.34988
            else:
                if v0 <= 0.4804:
                    if v3 <= 2.25:
                        if v3 <= -2.75:
                            rf_p += -0.30351
                        else:
                            rf_p += 0.02247
                    else:
                        if v3 <= 3.75:
                            rf_p += 0.35795
                        else:
                            rf_p += 0.79232
                else:
                    if v1 <= 11.0:
                        if v2 <= 3.4081:
                            rf_p += -0.77161
                        else:
                            rf_p += -1.94142
                    else:
                        if v0 <= 0.7817:
                            rf_p += -0.01203
                        else:
                            rf_p += -0.76188
    if v1 <= 5.5:
        if v2 <= 0.8712:
            rf_p += 2.83051
        else:
            rf_p += 0.68628
    else:
        if v0 <= -0.5635:
            if v1 <= 12.0:
                if v3 <= 4.25:
                    if v0 <= -0.6569:
                        if v0 <= -0.7287:
                            rf_p += 1.99962
                        else:
                            rf_p += 1.37187
                    else:
                        if v1 <= 10.5:
                            rf_p += 1.09091
                        else:
                            rf_p += 0.25249
                else:
                    rf_p += -0.13818
            else:
                if v3 <= 3.75:
                    rf_p += -0.10649
                else:
                    rf_p += 0.34101
        else:
            if v0 <= -0.0238:
                if v2 <= -1.0781:
                    if v2 <= -2.4437:
                        if v3 <= -0.75:
                            rf_p += -0.83599
                        else:
                            rf_p += 0.02192
                    else:
                        if v1 <= 9.5:
                            rf_p += -1.28246
                        else:
                            rf_p += -0.42023
                else:
                    if v0 <= -0.1909:
                        if v4 <= 1.9177:
                            rf_p += -2.75031
                        else:
                            rf_p += -2.42735
                    else:
                        rf_p += -3.06346
            else:
                if v1 <= 8.5:
                    if v0 <= 0.424:
                        if v4 <= 1.9948:
                            rf_p += 3.13119
                        else:
                            rf_p += 1.89949
                    else:
                        if v1 <= 7.0:
                            rf_p += 0.96436
                        else:
                            rf_p += 1.78512
                else:
                    if v0 <= 0.5147:
                        if v3 <= 4.25:
                            rf_p += -0.00248
                        else:
                            rf_p += 0.79527
                    else:
                        if v1 <= 11.0:
                            rf_p += -1.17247
                        else:
                            rf_p += -0.07869

    # 最终预测值 = 线性基座 + 残差均值
    return base_p + (rf_p / 15)
def predict_root_change(f):
    v0 = f.get('imbalance', 0.0)
    v1 = f.get('spread', 0.0)
    v2 = f.get('micro_price_diff', 0.0)
    v3 = f.get('momentum_5', 0.0)
    v4 = f.get('volatility_10', 0.0)

    # --- 线性/AR趋势基座预测 ---
    base_p = 0.426787 + (11.169516 * v0) - (0.014497 * v1) - (1.055949 * v2) - (0.170146 * v3) - (0.042872 * v4)

    # --- 随机森林非线性残差预测 ---
    rf_p = 0.0
    if v0 <= 0.3772:
        if v1 <= 2.5:
            if v2 <= 0.2308:
                if v2 <= 0.1579:
                    rf_p += 2.89092
                else:
                    rf_p += 2.16626
            else:
                if v4 <= 1.5816:
                    rf_p += 0.41099
                else:
                    rf_p += 1.26848
        else:
            if v0 <= 0.0217:
                if v1 <= 6.5:
                    if v0 <= -0.3798:
                        if v4 <= 1.7892:
                            rf_p += 1.131
                        else:
                            rf_p += -0.23651
                    else:
                        if v2 <= -0.2368:
                            rf_p += -1.48857
                        else:
                            rf_p += -3.14174
                else:
                    if v3 <= 4.75:
                        if v1 <= 8.5:
                            rf_p += 1.47602
                        else:
                            rf_p += -0.03411
                    else:
                        if v1 <= 13.5:
                            rf_p += 0.64891
                        else:
                            rf_p += 1.24413
            else:
                if v2 <= 0.2657:
                    rf_p += 1.83736
                else:
                    if v1 <= 16.5:
                        if v0 <= 0.2764:
                            rf_p += 0.39297
                        else:
                            rf_p += 0.10265
                    else:
                        if v4 <= 0.8707:
                            rf_p += 0.78201
                        else:
                            rf_p += 1.31849
    else:
        if v1 <= 15.5:
            if v0 <= 0.5292:
                if v4 <= 2.1376:
                    if v1 <= 14.5:
                        if v3 <= -0.25:
                            rf_p += -0.6098
                        else:
                            rf_p += -1.20843
                    else:
                        if v4 <= 1.7147:
                            rf_p += -0.29204
                        else:
                            rf_p += -0.81464
                else:
                    rf_p += 0.18278
            else:
                rf_p += -1.3915
        else:
            if v4 <= 1.9476:
                if v3 <= -0.75:
                    if v0 <= 0.4606:
                        if v4 <= 0.874:
                            rf_p += 0.51605
                        else:
                            rf_p += -0.21267
                    else:
                        rf_p += -0.68664
                else:
                    if v4 <= 0.8604:
                        rf_p += -0.08407
                    else:
                        if v4 <= 1.1112:
                            rf_p += 0.60142
                        else:
                            rf_p += 0.31364
            else:
                rf_p += -0.52852
    if v1 <= 2.5:
        if v2 <= 0.2941:
            if v2 <= 0.1428:
                rf_p += 3.0455
            else:
                if v2 <= 0.2308:
                    rf_p += 1.93748
                else:
                    rf_p += 1.11319
        else:
            if v2 <= 0.4667:
                rf_p += -0.06138
            else:
                rf_p += -1.77576
    else:
        if v0 <= 0.382:
            if v0 <= 0.0501:
                if v1 <= 6.5:
                    if v0 <= -0.3982:
                        if v0 <= -0.5292:
                            rf_p += 1.10394
                        else:
                            rf_p += 0.20539
                    else:
                        if v3 <= 4.25:
                            rf_p += -0.29052
                        else:
                            rf_p += -1.99198
                else:
                    if v3 <= 4.25:
                        if v1 <= 8.5:
                            rf_p += 1.13853
                        else:
                            rf_p += -0.03833
                    else:
                        if v4 <= 1.9134:
                            rf_p += 0.92973
                        else:
                            rf_p += 0.49876
            else:
                if v2 <= 0.3693:
                    rf_p += 2.15046
                else:
                    if v0 <= 0.2612:
                        if v2 <= 0.7029:
                            rf_p += -0.60599
                        else:
                            rf_p += 0.6307
                    else:
                        if v1 <= 14.5:
                            rf_p += -0.03953
                        else:
                            rf_p += 0.23624
        else:
            if v1 <= 12.5:
                if v4 <= 2.0241:
                    rf_p += -0.10651
                else:
                    rf_p += 0.91786
            else:
                if v1 <= 15.5:
                    if v1 <= 14.5:
                        if v4 <= 1.4814:
                            rf_p += -0.70465
                        else:
                            rf_p += -1.158
                    else:
                        if v3 <= -0.25:
                            rf_p += -0.53588
                        else:
                            rf_p += 0.19537
                else:
                    if v1 <= 16.5:
                        if v3 <= -0.25:
                            rf_p += -0.1857
                        else:
                            rf_p += 0.30244
                    else:
                        rf_p += 0.42027
    if v0 <= -0.3926:
        if v1 <= 15.5:
            if v4 <= 1.8653:
                if v3 <= 2.25:
                    if v4 <= 0.7791:
                        rf_p += 1.10303
                    else:
                        if v0 <= -0.4606:
                            rf_p += 0.69994
                        else:
                            rf_p += 0.35147
                else:
                    if v2 <= -3.2813:
                        rf_p += 0.45647
                    else:
                        if v2 <= -3.0:
                            rf_p += 1.53107
                        else:
                            rf_p += 0.87752
            else:
                if v2 <= -2.9773:
                    rf_p += 0.55957
                else:
                    if v2 <= -1.3647:
                        rf_p += -0.37212
                    else:
                        rf_p += 0.38317
        else:
            if v4 <= 0.8858:
                rf_p += 0.85356
            else:
                if v3 <= 2.25:
                    if v4 <= 1.0827:
                        rf_p += -0.92012
                    else:
                        if v3 <= 1.75:
                            rf_p += -0.3788
                        else:
                            rf_p += 0.09802
                else:
                    if v2 <= -3.5862:
                        rf_p += 0.30137
                    else:
                        rf_p += -0.05524
    else:
        if v0 <= -0.0557:
            if v1 <= 6.5:
                if v2 <= -0.2295:
                    if v0 <= -0.2744:
                        if v2 <= -0.5714:
                            rf_p += -1.62015
                        else:
                            rf_p += -0.79199
                    else:
                        if v4 <= 1.8667:
                            rf_p += -1.70686
                        else:
                            rf_p += -2.26151
                else:
                    rf_p += -3.57143
            else:
                if v1 <= 14.5:
                    if v1 <= 8.5:
                        rf_p += 1.81488
                    else:
                        if v1 <= 12.5:
                            rf_p += -0.79267
                        else:
                            rf_p += 0.17369
                else:
                    if v2 <= -2.1292:
                        if v4 <= 1.917:
                            rf_p += -0.32871
                        else:
                            rf_p += 0.23433
                    else:
                        if v4 <= 0.8858:
                            rf_p += -0.27522
                        else:
                            rf_p += -0.70055
        else:
            if v1 <= 8.5:
                if v2 <= 0.2971:
                    if v3 <= -1.75:
                        if v2 <= 0.2:
                            rf_p += 2.99244
                        else:
                            rf_p += 1.59259
                    else:
                        rf_p += 0.39511
                else:
                    if v0 <= 0.4919:
                        if v4 <= 1.8753:
                            rf_p += 0.0545
                        else:
                            rf_p += 0.92045
                    else:
                        if v2 <= 0.6:
                            rf_p += -1.54882
                        else:
                            rf_p += -0.60498
            else:
                if v3 <= 1.25:
                    if v1 <= 14.5:
                        if v3 <= -4.25:
                            rf_p += -1.08753
                        else:
                            rf_p += -0.0701
                    else:
                        if v0 <= 0.3732:
                            rf_p += 0.32745
                        else:
                            rf_p += -0.1779
                else:
                    if v3 <= 3.75:
                        if v4 <= 0.8612:
                            rf_p += 0.37634
                        else:
                            rf_p += 0.1427
                    else:
                        if v1 <= 13.5:
                            rf_p += 0.65401
                        else:
                            rf_p += 1.39104
    if v1 <= 2.5:
        if v2 <= 0.25:
            if v2 <= 0.1579:
                rf_p += 2.9193
            else:
                rf_p += 2.00084
        else:
            if v2 <= 0.4545:
                if v2 <= 0.375:
                    rf_p += 0.63265
                else:
                    rf_p += -0.20437
            else:
                rf_p += -1.19804
    else:
        if v0 <= -0.4037:
            if v1 <= 15.5:
                if v0 <= -0.5279:
                    rf_p += 1.46241
                else:
                    if v3 <= 4.75:
                        if v1 <= 14.5:
                            rf_p += 0.79551
                        else:
                            rf_p += 0.43577
                    else:
                        rf_p += 0.01186
            else:
                if v4 <= 0.9697:
                    rf_p += 0.39928
                else:
                    if v2 <= -3.726:
                        rf_p += 0.12509
                    else:
                        if v2 <= -3.4458:
                            rf_p += -1.05263
                        else:
                            rf_p += 0.05375
        else:
            if v1 <= 4.5:
                if v3 <= 2.25:
                    if v0 <= 0.3137:
                        rf_p += 2.29575
                    else:
                        rf_p += -0.69517
                else:
                    if v2 <= -0.2368:
                        if v1 <= 3.5:
                            rf_p += -1.03136
                        else:
                            rf_p += -1.86625
                    else:
                        rf_p += -3.40477
            else:
                if v1 <= 8.5:
                    if v2 <= 0.3568:
                        if v3 <= 0.75:
                            rf_p += 2.26614
                        else:
                            rf_p += -0.23104
                    else:
                        if v4 <= 1.5851:
                            rf_p += -0.27107
                        else:
                            rf_p += 0.70495
                else:
                    if v3 <= 4.25:
                        if v3 <= -3.75:
                            rf_p += -0.70291
                        else:
                            rf_p += -0.03205
                    else:
                        if v4 <= 2.0514:
                            rf_p += 0.92464
                        else:
                            rf_p += 0.4189
    if v1 <= 2.5:
        if v2 <= 0.2941:
            if v2 <= 0.1579:
                rf_p += 3.26399
            else:
                if v2 <= 0.2308:
                    rf_p += 2.24637
                else:
                    rf_p += 1.19387
        else:
            if v2 <= 0.4545:
                rf_p += -0.34754
            else:
                rf_p += -1.71975
    else:
        if v1 <= 4.5:
            if v3 <= -2.0:
                if v2 <= 0.5901:
                    rf_p += 2.85881
                else:
                    rf_p += -0.91542
            else:
                if v0 <= -0.2899:
                    if v2 <= -0.75:
                        rf_p += 1.34501
                    else:
                        if v2 <= -0.5313:
                            rf_p += -0.9916
                        else:
                            rf_p += -0.28915
                else:
                    if v0 <= -0.1181:
                        if v0 <= -0.1882:
                            rf_p += -1.8018
                        else:
                            rf_p += -2.38372
                    else:
                        rf_p += -3.57199
        else:
            if v3 <= 4.25:
                if v0 <= -0.3586:
                    if v1 <= 15.5:
                        if v3 <= 0.25:
                            rf_p += -0.40325
                        else:
                            rf_p += 0.48546
                    else:
                        if v3 <= 2.75:
                            rf_p += -0.10839
                        else:
                            rf_p += 0.61849
                else:
                    if v2 <= -0.8167:
                        if v1 <= 14.5:
                            rf_p += -0.03014
                        else:
                            rf_p += -0.3959
                    else:
                        if v1 <= 8.5:
                            rf_p += 0.75944
                        else:
                            rf_p += -0.00618
            else:
                if v1 <= 9.0:
                    rf_p += -0.13986
                else:
                    if v3 <= 5.25:
                        if v4 <= 1.8582:
                            rf_p += 0.66397
                        else:
                            rf_p += 0.36076
                    else:
                        if v4 <= 1.7045:
                            rf_p += 1.07482
                        else:
                            rf_p += 0.79071
    if v0 <= -0.4514:
        if v1 <= 5.5:
            if v0 <= -0.5192:
                rf_p += 1.83948
            else:
                rf_p += 0.8532
        else:
            if v2 <= -2.7283:
                if v3 <= 1.25:
                    rf_p += -0.13847
                else:
                    if v2 <= -3.3678:
                        if v4 <= 0.8882:
                            rf_p += 0.89519
                        else:
                            rf_p += 0.5185
                    else:
                        rf_p += 1.01933
            else:
                rf_p += -0.67503
    else:
        if v0 <= -0.0557:
            if v1 <= 6.5:
                if v2 <= -0.2368:
                    if v2 <= -0.3974:
                        if v1 <= 3.5:
                            rf_p += -0.70777
                        else:
                            rf_p += -1.35219
                    else:
                        if v4 <= 1.8088:
                            rf_p += -1.18147
                        else:
                            rf_p += -2.04855
                else:
                    rf_p += -3.77819
            else:
                if v0 <= -0.3238:
                    if v1 <= 14.5:
                        if v2 <= -3.0:
                            rf_p += 0.89668
                        else:
                            rf_p += 0.33196
                    else:
                        if v1 <= 16.5:
                            rf_p += -0.03842
                        else:
                            rf_p += -0.59282
                else:
                    if v1 <= 9.5:
                        if v2 <= -0.6429:
                            rf_p += 0.76468
                        else:
                            rf_p += 0.44308
                    else:
                        if v1 <= 15.5:
                            rf_p += -0.29382
                        else:
                            rf_p += -0.62009
        else:
            if v1 <= 3.5:
                if v0 <= 0.3137:
                    if v0 <= 0.2265:
                        if v3 <= -3.75:
                            rf_p += 2.7599
                        else:
                            rf_p += 2.08156
                    else:
                        rf_p += 1.2656
                else:
                    if v0 <= 0.4416:
                        rf_p += 0.13865
                    else:
                        if v2 <= 0.5549:
                            rf_p += -0.93667
                        else:
                            rf_p += -1.35147
            else:
                if v3 <= 1.25:
                    if v1 <= 14.5:
                        if v2 <= 2.5:
                            rf_p += -0.06231
                        else:
                            rf_p += -0.59282
                    else:
                        if v0 <= 0.3732:
                            rf_p += 0.32107
                        else:
                            rf_p += -0.15786
                else:
                    if v1 <= 10.5:
                        rf_p += -0.91247
                    else:
                        if v3 <= 3.75:
                            rf_p += 0.25682
                        else:
                            rf_p += 0.69718
    if v1 <= 2.5:
        if v2 <= 0.2941:
            if v2 <= 0.2308:
                if v2 <= 0.1579:
                    rf_p += 2.9682
                else:
                    rf_p += 2.18497
            else:
                rf_p += 1.10951
        else:
            if v2 <= 0.4606:
                rf_p += -0.0749
            else:
                rf_p += -1.78617
    else:
        if v1 <= 4.5:
            if v0 <= -0.4606:
                rf_p += 1.48016
            else:
                if v3 <= -3.25:
                    if v2 <= 0.4706:
                        rf_p += 2.46872
                    else:
                        rf_p += -0.88054
                else:
                    if v0 <= -0.2899:
                        if v2 <= -0.5625:
                            rf_p += -0.89854
                        else:
                            rf_p += -0.46321
                    else:
                        if v2 <= -0.2368:
                            rf_p += -1.75136
                        else:
                            rf_p += -2.81
        else:
            if v3 <= 2.75:
                if v1 <= 8.5:
                    if v2 <= 0.3763:
                        if v3 <= 0.0:
                            rf_p += 2.15274
                        else:
                            rf_p += -0.39107
                    else:
                        if v4 <= 1.7442:
                            rf_p += -0.55663
                        else:
                            rf_p += 0.63086
                else:
                    if v3 <= -3.75:
                        if v4 <= 1.5816:
                            rf_p += 0.27385
                        else:
                            rf_p += -0.81671
                    else:
                        if v0 <= 0.3732:
                            rf_p += -0.00682
                        else:
                            rf_p += -0.2681
            else:
                if v2 <= -0.1931:
                    if v2 <= -2.691:
                        if v0 <= -0.4037:
                            rf_p += 0.79222
                        else:
                            rf_p += 0.27237
                    else:
                        if v3 <= 6.75:
                            rf_p += -0.24455
                        else:
                            rf_p += 0.45752
                else:
                    if v4 <= 1.506:
                        if v2 <= -0.0:
                            rf_p += 0.65161
                        else:
                            rf_p += 0.18928
                    else:
                        if v3 <= 4.25:
                            rf_p += 1.3949
                        else:
                            rf_p += 0.80138
    if v0 <= 0.3926:
        if v1 <= 2.5:
            if v2 <= 0.2308:
                if v2 <= 0.1765:
                    rf_p += 2.81644
                else:
                    rf_p += 1.89218
            else:
                if v2 <= 0.2941:
                    rf_p += 0.92105
                else:
                    rf_p += -0.02028
        else:
            if v1 <= 4.5:
                if v3 <= -1.25:
                    rf_p += 2.12858
                else:
                    if v0 <= -0.3982:
                        if v2 <= -0.8077:
                            rf_p += 1.20982
                        else:
                            rf_p += 0.70303
                    else:
                        if v0 <= -0.1882:
                            rf_p += -1.31061
                        else:
                            rf_p += -3.02329
            else:
                if v3 <= 4.25:
                    if v2 <= 0.6372:
                        if v0 <= -0.3732:
                            rf_p += 0.34878
                        else:
                            rf_p += -0.05019
                    else:
                        if v0 <= 0.224:
                            rf_p += 0.70637
                        else:
                            rf_p += 0.15165
                else:
                    if v1 <= 9.0:
                        rf_p += -0.42426
                    else:
                        if v3 <= 6.25:
                            rf_p += 0.67585
                        else:
                            rf_p += 1.16896
    else:
        if v1 <= 14.5:
            if v0 <= 0.5683:
                if v4 <= 1.9736:
                    if v1 <= 12.0:
                        rf_p += -0.34149
                    else:
                        if v3 <= -1.75:
                            rf_p += -1.56242
                        else:
                            rf_p += -0.66976
                else:
                    rf_p += 0.15866
            else:
                rf_p += -1.36696
        else:
            if v3 <= -0.25:
                if v3 <= -1.75:
                    if v4 <= 1.0082:
                        rf_p += -0.33309
                    else:
                        rf_p += -0.90703
                else:
                    if v4 <= 0.8882:
                        if v4 <= 0.7932:
                            rf_p += -0.28161
                        else:
                            rf_p += -0.69992
                    else:
                        if v3 <= -1.25:
                            rf_p += -0.57801
                        else:
                            rf_p += 0.23163
            else:
                if v1 <= 15.5:
                    rf_p += -0.02816
                else:
                    rf_p += 0.45264
    if v1 <= 2.5:
        if v2 <= 0.25:
            if v4 <= 1.6604:
                rf_p += 2.30016
            else:
                rf_p += 2.71824
        else:
            if v2 <= 0.4545:
                if v2 <= 0.375:
                    rf_p += 0.57717
                else:
                    rf_p += -0.23571
            else:
                rf_p += -1.3931
    else:
        if v1 <= 4.5:
            if v3 <= -2.0:
                if v2 <= 0.4286:
                    rf_p += 2.79833
                else:
                    rf_p += -0.09104
            else:
                if v0 <= -0.4202:
                    if v4 <= 1.7981:
                        rf_p += 0.59642
                    else:
                        rf_p += 0.76413
                else:
                    if v2 <= -0.2256:
                        if v1 <= 3.5:
                            rf_p += -1.07618
                        else:
                            rf_p += -1.93928
                    else:
                        rf_p += -3.24488
        else:
            if v3 <= 3.75:
                if v0 <= -0.3586:
                    if v1 <= 15.5:
                        if v3 <= 1.75:
                            rf_p += 0.23792
                        else:
                            rf_p += 0.66978
                    else:
                        if v2 <= -3.726:
                            rf_p += 0.29874
                        else:
                            rf_p += -0.27997
                else:
                    if v2 <= -0.6429:
                        if v1 <= 14.5:
                            rf_p += -0.01712
                        else:
                            rf_p += -0.4257
                    else:
                        if v3 <= 1.25:
                            rf_p += -0.04986
                        else:
                            rf_p += 0.18878
            else:
                if v1 <= 8.5:
                    rf_p += -0.49015
                else:
                    if v4 <= 1.352:
                        rf_p += -0.02893
                    else:
                        if v3 <= 6.75:
                            rf_p += 0.73849
                        else:
                            rf_p += 1.14796
    if v1 <= 2.5:
        if v2 <= 0.3333:
            if v2 <= 0.2:
                rf_p += 3.20083
            else:
                rf_p += 1.4221
        else:
            if v2 <= 0.4667:
                rf_p += -0.26114
            else:
                rf_p += -1.69975
    else:
        if v1 <= 4.5:
            if v3 <= -2.0:
                if v2 <= 0.4706:
                    rf_p += 2.42559
                else:
                    rf_p += -0.4381
            else:
                if v0 <= -0.1882:
                    if v0 <= -0.4606:
                        rf_p += 1.10457
                    else:
                        if v0 <= -0.3137:
                            rf_p += -0.64862
                        else:
                            rf_p += -1.28797
                else:
                    if v0 <= -0.1181:
                        rf_p += -2.46617
                    else:
                        rf_p += -3.42353
        else:
            if v3 <= 3.75:
                if v1 <= 8.5:
                    if v2 <= 0.3763:
                        if v3 <= -0.75:
                            rf_p += 2.45063
                        else:
                            rf_p += -0.01137
                    else:
                        if v4 <= 1.5606:
                            rf_p += -0.44172
                        else:
                            rf_p += 0.55885
                else:
                    if v0 <= 0.3901:
                        if v2 <= 0.7143:
                            rf_p += -0.01379
                        else:
                            rf_p += 0.26694
                    else:
                        if v1 <= 14.5:
                            rf_p += -0.69152
                        else:
                            rf_p += -0.19781
            else:
                if v1 <= 8.0:
                    rf_p += -0.41643
                else:
                    if v4 <= 1.5092:
                        if v4 <= 1.241:
                            rf_p += 0.6093
                        else:
                            rf_p += -0.03434
                    else:
                        if v4 <= 1.698:
                            rf_p += 1.24386
                        else:
                            rf_p += 0.7064
    if v1 <= 2.5:
        if v2 <= 0.25:
            if v2 <= 0.1339:
                rf_p += 3.10644
            else:
                rf_p += 1.91562
        else:
            if v2 <= 0.4545:
                if v2 <= 0.3333:
                    rf_p += 0.32548
                else:
                    rf_p += -0.41328
            else:
                rf_p += -1.48531
    else:
        if v0 <= -0.3926:
            if v2 <= -3.1909:
                if v1 <= 14.5:
                    if v3 <= 1.75:
                        rf_p += 0.45197
                    else:
                        rf_p += 0.69371
                else:
                    if v3 <= 1.25:
                        if v4 <= 1.4552:
                            rf_p += -0.36699
                        else:
                            rf_p += -0.62419
                    else:
                        if v4 <= 0.9406:
                            rf_p += 0.39959
                        else:
                            rf_p += 0.02753
            else:
                if v4 <= 1.0361:
                    if v2 <= -3.0556:
                        rf_p += 1.31836
                    else:
                        rf_p += 0.68448
                else:
                    if v1 <= 3.5:
                        rf_p += 1.16445
                    else:
                        if v2 <= -2.463:
                            rf_p += 0.46938
                        else:
                            rf_p += 0.07956
        else:
            if v1 <= 4.5:
                if v3 <= -1.25:
                    if v2 <= 0.4349:
                        rf_p += 2.85474
                    else:
                        rf_p += -0.13739
                else:
                    if v2 <= -0.2368:
                        if v0 <= -0.2899:
                            rf_p += -0.91157
                        else:
                            rf_p += -1.74028
                    else:
                        rf_p += -3.62348
            else:
                if v3 <= 4.25:
                    if v1 <= 8.5:
                        if v2 <= 0.9151:
                            rf_p += 1.18061
                        else:
                            rf_p += -0.01194
                    else:
                        if v3 <= -3.75:
                            rf_p += -0.75386
                        else:
                            rf_p += -0.02812
                else:
                    if v0 <= -0.1926:
                        rf_p += 0.15746
                    else:
                        if v1 <= 14.5:
                            rf_p += 0.78409
                        else:
                            rf_p += 1.24424
    if v1 <= 2.5:
        if v2 <= 0.25:
            if v2 <= 0.1579:
                rf_p += 3.41353
            else:
                rf_p += 2.20287
        else:
            if v2 <= 0.4545:
                if v2 <= 0.375:
                    rf_p += 0.45312
                else:
                    rf_p += -0.36358
            else:
                rf_p += -1.72681
    else:
        if v0 <= -0.4096:
            if v1 <= 15.5:
                if v3 <= 6.25:
                    if v3 <= 2.25:
                        if v3 <= 1.25:
                            rf_p += 0.10809
                        else:
                            rf_p += 0.49133
                    else:
                        if v4 <= 1.2327:
                            rf_p += 1.40541
                        else:
                            rf_p += 0.70975
                else:
                    rf_p += -0.16516
            else:
                if v3 <= 2.25:
                    if v4 <= 1.2047:
                        rf_p += 0.14528
                    else:
                        rf_p += -0.54447
                else:
                    if v4 <= 1.2047:
                        rf_p += 0.11552
                    else:
                        rf_p += 0.57001
        else:
            if v1 <= 4.5:
                if v3 <= -1.25:
                    if v2 <= 0.4286:
                        rf_p += 2.61078
                    else:
                        rf_p += -0.01329
                else:
                    if v2 <= -0.2295:
                        if v2 <= -0.4286:
                            rf_p += -1.00707
                        else:
                            rf_p += -1.74041
                    else:
                        rf_p += -3.5777
            else:
                if v3 <= 4.25:
                    if v1 <= 8.5:
                        if v3 <= -1.25:
                            rf_p += 1.18541
                        else:
                            rf_p += -0.44942
                    else:
                        if v3 <= -3.25:
                            rf_p += -0.66308
                        else:
                            rf_p += -0.02513
                else:
                    if v0 <= -0.1631:
                        rf_p += 0.33389
                    else:
                        if v1 <= 12.5:
                            rf_p += 0.69612
                        else:
                            rf_p += 0.95631
    if v0 <= 0.3926:
        if v1 <= 2.5:
            if v2 <= 0.2308:
                if v2 <= 0.1579:
                    rf_p += 3.01642
                else:
                    rf_p += 2.07454
            else:
                rf_p += 0.52399
        else:
            if v0 <= 0.0217:
                if v1 <= 6.5:
                    if v0 <= -0.4202:
                        if v0 <= -0.5292:
                            rf_p += 1.09831
                        else:
                            rf_p += -0.02232
                    else:
                        if v0 <= -0.1504:
                            rf_p += -1.46741
                        else:
                            rf_p += -2.47208
                else:
                    if v3 <= 4.75:
                        if v1 <= 8.5:
                            rf_p += 1.35478
                        else:
                            rf_p += -0.03781
                    else:
                        if v1 <= 13.5:
                            rf_p += 0.55129
                        else:
                            rf_p += 1.39642
            else:
                if v1 <= 4.0:
                    rf_p += 1.92503
                else:
                    if v0 <= 0.2764:
                        if v1 <= 16.5:
                            rf_p += 0.43362
                        else:
                            rf_p += 1.6448
                    else:
                        if v2 <= 2.6667:
                            rf_p += 0.01444
                        else:
                            rf_p += 0.3869
    else:
        if v1 <= 15.5:
            if v2 <= 0.6302:
                rf_p += -1.39015
            else:
                if v1 <= 12.5:
                    if v0 <= 0.5292:
                        rf_p += 0.79948
                    else:
                        rf_p += -0.52148
                else:
                    if v2 <= 3.4091:
                        if v4 <= 1.8318:
                            rf_p += -0.81232
                        else:
                            rf_p += -0.17158
                    else:
                        if v4 <= 0.8975:
                            rf_p += 0.05657
                        else:
                            rf_p += -0.46314
        else:
            if v3 <= -0.25:
                if v4 <= 0.7817:
                    rf_p += 0.287
                else:
                    if v2 <= 3.8142:
                        if v0 <= 0.4156:
                            rf_p += 0.03204
                        else:
                            rf_p += -0.94486
                    else:
                        rf_p += 0.11099
            else:
                rf_p += 0.66343
    if v0 <= 0.3772:
        if v1 <= 2.5:
            if v2 <= 0.25:
                if v2 <= 0.1765:
                    rf_p += 2.80246
                else:
                    rf_p += 1.78809
            else:
                rf_p += 0.48024
        else:
            if v0 <= 0.0501:
                if v1 <= 5.5:
                    if v0 <= -0.3137:
                        if v0 <= -0.4833:
                            rf_p += 1.31932
                        else:
                            rf_p += -0.28839
                    else:
                        if v3 <= 4.25:
                            rf_p += -0.4896
                        else:
                            rf_p += -2.41301
                else:
                    if v3 <= 4.25:
                        if v1 <= 8.5:
                            rf_p += 1.17684
                        else:
                            rf_p += -0.01324
                    else:
                        if v1 <= 9.5:
                            rf_p += -0.10991
                        else:
                            rf_p += 0.75322
            else:
                if v1 <= 6.0:
                    rf_p += 2.24909
                else:
                    if v0 <= 0.2764:
                        if v1 <= 16.5:
                            rf_p += 0.49351
                        else:
                            rf_p += 1.5315
                    else:
                        if v1 <= 14.5:
                            rf_p += -0.22519
                        else:
                            rf_p += 0.16428
    else:
        if v1 <= 15.5:
            if v0 <= 0.5219:
                if v4 <= 2.0467:
                    if v2 <= 3.4091:
                        if v3 <= -2.25:
                            rf_p += -0.15716
                        else:
                            rf_p += -0.69648
                    else:
                        if v3 <= -0.75:
                            rf_p += -0.48043
                        else:
                            rf_p += 0.12614
                else:
                    rf_p += 0.69093
            else:
                if v4 <= 1.7903:
                    rf_p += -1.38361
                else:
                    rf_p += -0.86061
        else:
            if v1 <= 16.5:
                if v3 <= -0.25:
                    if v4 <= 0.8001:
                        rf_p += 0.11994
                    else:
                        if v4 <= 0.9523:
                            rf_p += -1.04879
                        else:
                            rf_p += -0.07965
                else:
                    rf_p += 0.3275
            else:
                rf_p += 0.52473
    if v1 <= 2.5:
        if v2 <= 0.25:
            if v2 <= 0.1579:
                rf_p += 3.24618
            else:
                rf_p += 2.01073
        else:
            if v2 <= 0.4118:
                rf_p += 0.59524
            else:
                rf_p += -0.87187
    else:
        if v0 <= -0.3675:
            if v1 <= 15.5:
                if v2 <= -0.75:
                    if v1 <= 4.5:
                        rf_p += 1.23894
                    else:
                        if v1 <= 7.5:
                            rf_p += -0.32151
                        else:
                            rf_p += 0.5948
                else:
                    rf_p += -0.76686
            else:
                if v0 <= -0.4606:
                    if v4 <= 1.1235:
                        rf_p += 0.14462
                    else:
                        rf_p += 0.43662
                else:
                    if v2 <= -3.5:
                        rf_p += -1.24869
                    else:
                        if v4 <= 0.9317:
                            rf_p += -0.31699
                        else:
                            rf_p += 0.11199
        else:
            if v0 <= -0.0557:
                if v1 <= 6.5:
                    if v2 <= -0.2368:
                        if v0 <= -0.2899:
                            rf_p += -0.62698
                        else:
                            rf_p += -1.43023
                    else:
                        rf_p += -3.16165
                else:
                    if v1 <= 8.5:
                        rf_p += 1.12098
                    else:
                        if v0 <= -0.2764:
                            rf_p += -0.09439
                        else:
                            rf_p += -0.42352
            else:
                if v3 <= 1.25:
                    if v1 <= 8.5:
                        if v2 <= 0.5714:
                            rf_p += 1.72479
                        else:
                            rf_p += -0.02378
                    else:
                        if v1 <= 14.5:
                            rf_p += -0.08928
                        else:
                            rf_p += 0.1702
                else:
                    if v1 <= 10.5:
                        rf_p += -1.43943
                    else:
                        if v3 <= 2.75:
                            rf_p += 0.22552
                        else:
                            rf_p += 0.78829

    # 最终预测值 = 线性基座 + 残差均值
    return base_p + (rf_p / 15)

class Trader:
    OSMIUM_LIMIT = 80
    PEPPER_LIMIT = 80
    PEPPER_CLEAR_START_TS = 98500
    PEPPER_FORCE_LIQ_TS = 99700

    def __init__(self):
        
        self.osmium_mid_history = []
        self.pepper_mid_history = []
        self.current_timestamp = 0

    def run(self, state: TradingState):
        result = {}
        conversions = 0
        self.current_timestamp = getattr(state, "timestamp", 0)
        
        
        for product in state.order_depths:
            order_depth = state.order_depths[product]
            current_position = state.position.get(product, 0)
            
            if product == 'ASH_COATED_OSMIUM':
                result[product] = self.trade_osmium(order_depth, current_position)
            elif product == 'INTARIAN_PEPPER_ROOT':
                result[product] = self.trade_pepper(order_depth, current_position)
                
        return result, conversions, ""
      


    def trade_osmium(self, order_depth: OrderDepth, current_position: int) -> List[Order]:
        orders: List[Order] = []
        buy_capacity = self.OSMIUM_LIMIT - current_position
        sell_capacity = -self.OSMIUM_LIMIT - current_position

        if not order_depth.sell_orders or not order_depth.buy_orders:
            return orders

        best_ask = min(order_depth.sell_orders.keys())
        best_bid = max(order_depth.buy_orders.keys())
        ask_vol = -order_depth.sell_orders[best_ask]
        bid_vol = order_depth.buy_orders[best_bid]
        
        mid_price = (best_ask + best_bid) / 2.0

      
        self.osmium_mid_history.append(mid_price)
        if len(self.osmium_mid_history) > 10:
            self.osmium_mid_history.pop(0)

        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-8)
        spread = best_ask - best_bid
        micro_price = (best_bid * ask_vol + best_ask * bid_vol) / (bid_vol + ask_vol + 1e-8)
        micro_price_diff = micro_price - mid_price
        momentum_5 = mid_price - self.osmium_mid_history[-6] if len(self.osmium_mid_history) >= 6 else 0.0
        
        if len(self.osmium_mid_history) >= 2:
            mean = sum(self.osmium_mid_history) / len(self.osmium_mid_history)
            variance = sum((x - mean) ** 2 for x in self.osmium_mid_history) / len(self.osmium_mid_history)
            volatility_10 = math.sqrt(variance)
        else:
            volatility_10 = 0.0

        features = {
            'imbalance': imbalance, 'spread': spread,
            'micro_price_diff': micro_price_diff, 'momentum_5': momentum_5, 'volatility_10': volatility_10
        }



        predicted_change = predict_osmium_change(features)
        fair_value = mid_price + predicted_change 

 
        TAKER_OPEN_EDGE = 0.25  
    
        TAKER_CLOSE_EDGE = 0.0  

        for ask_price, a_vol in list(order_depth.sell_orders.items()):
            current_edge = TAKER_CLOSE_EDGE if current_position < 0 else TAKER_OPEN_EDGE
            if ask_price < (fair_value - current_edge) and buy_capacity > 0:
                vol_to_buy = min(-a_vol, buy_capacity)
                orders.append(Order('ASH_COATED_OSMIUM', ask_price, vol_to_buy))
                buy_capacity -= vol_to_buy

        for bid_price, b_vol in list(order_depth.buy_orders.items()):
            current_edge = TAKER_CLOSE_EDGE if current_position > 0 else TAKER_OPEN_EDGE
            if bid_price > (fair_value + current_edge) and sell_capacity < 0:
                vol_to_sell = max(-b_vol, sell_capacity)
                orders.append(Order('ASH_COATED_OSMIUM', bid_price, vol_to_sell))
                sell_capacity -= vol_to_sell

 
        STRONG_TREND = 0.25 

        if predicted_change > STRONG_TREND:
      
            sell_capacity = 0 
        elif predicted_change < -STRONG_TREND:
            
            buy_capacity = 0

        MAKER_MARGIN = 0.3
        
        ideal_bid = math.floor(fair_value - MAKER_MARGIN)
        ideal_ask = math.ceil(fair_value + MAKER_MARGIN)


        my_bid = min(best_bid + 1, ideal_bid)
        my_ask = max(best_ask - 1, ideal_ask)

        if abs(predicted_change) <= STRONG_TREND:
            if current_position >= 68:
    
                my_ask -= 2  
                my_bid -= 2  
            elif current_position >= 25:
       
                my_ask -= 1  
                my_bid -= 1  
            

            if current_position <= -65:
     
                my_bid += 2  
                my_ask += 2  
            elif current_position <= -45:
                my_bid += 1  
                my_ask += 1  

        my_bid = min(my_bid, best_ask - 1)
        my_ask = max(my_ask, best_bid + 1)

 
        if buy_capacity > 0:
            orders.append(Order('ASH_COATED_OSMIUM', my_bid, buy_capacity))
        if sell_capacity < 0:
            orders.append(Order('ASH_COATED_OSMIUM', my_ask, sell_capacity))

        return orders

    def trade_pepper(self, order_depth: OrderDepth, current_position: int) -> List[Order]:
        orders: List[Order] = []
        symbol = 'INTARIAN_PEPPER_ROOT'
        ts = self.current_timestamp
        buy_capacity = self.PEPPER_LIMIT - current_position
        sell_capacity = -self.PEPPER_LIMIT - current_position

        if not order_depth.sell_orders or not order_depth.buy_orders:
            return orders

        best_ask = min(order_depth.sell_orders.keys())
        best_bid = max(order_depth.buy_orders.keys())
        ask_vol = -order_depth.sell_orders[best_ask]
        bid_vol = order_depth.buy_orders[best_bid]
        mid_price = (best_ask + best_bid) / 2.0
        spread = best_ask - best_bid

        self.pepper_mid_history.append(mid_price)
        if len(self.pepper_mid_history) > 10:
            self.pepper_mid_history.pop(0)

        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-8)
        micro_price = (best_bid * ask_vol + best_ask * bid_vol) / (bid_vol + ask_vol + 1e-8)
        micro_price_diff = micro_price - mid_price
        momentum_5 = mid_price - self.pepper_mid_history[-6] if len(self.pepper_mid_history) >= 6 else 0.0

        if len(self.pepper_mid_history) >= 2:
            mean = sum(self.pepper_mid_history) / len(self.pepper_mid_history)
            variance = sum((x - mean) ** 2 for x in self.pepper_mid_history) / len(self.pepper_mid_history)
            volatility_10 = math.sqrt(variance)
        else:
            volatility_10 = 0.0

        features = {
            'imbalance': imbalance,
            'spread': spread,
            'micro_price_diff': micro_price_diff,
            'momentum_5': momentum_5,
            'volatility_10': volatility_10
        }

        predicted_change = max(-3.0, min(3.0, predict_root_change(features)))
        fair_value = mid_price + predicted_change

        trend_bias = 1.5
        if predicted_change > 1.5:
            trend_bias += 0.8

        inventory_skew = (current_position / self.PEPPER_LIMIT) * 1.5
        adjusted_fv = fair_value + trend_bias - inventory_skew

        # 参考高收益版本的主体逻辑保持不动；只有在非常接近结束时才限制仓位
        if ts < self.PEPPER_CLEAR_START_TS:
            taker_buy_margin = 0.5 if predicted_change > 1.0 else 0.0
            for ask_price, a_vol in list(order_depth.sell_orders.items()):
                if ask_price <= (adjusted_fv + taker_buy_margin) and buy_capacity > 0:
                    vol_to_buy = min(-a_vol, buy_capacity)
                    orders.append(Order(symbol, ask_price, vol_to_buy))
                    buy_capacity -= vol_to_buy

            for bid_price, b_vol in list(order_depth.buy_orders.items()):
                if bid_price >= (adjusted_fv + 2.0) and sell_capacity < 0:
                    vol_to_sell = max(-b_vol, sell_capacity)
                    orders.append(Order(symbol, bid_price, vol_to_sell))
                    sell_capacity -= vol_to_sell

            my_bid = min(best_bid + 1, math.floor(adjusted_fv))
            my_ask = max(best_ask, math.ceil(adjusted_fv + 1.5))

            if current_position >= 75:
                my_ask = min(my_ask, best_ask - 1)
            elif current_position >= 55:
                my_ask = min(my_ask, best_ask)

            if current_position <= 25:
                sell_capacity = 0
                if current_position <= 10:
                    my_bid = min(best_bid + 2, math.floor(adjusted_fv + 1.0))

            if current_position < 0:
                my_bid = best_ask
                sell_capacity = 0

            my_bid = min(my_bid, best_ask - 1)
            my_ask = max(my_ask, best_bid + 1)

            if buy_capacity > 0:
                orders.append(Order(symbol, my_bid, buy_capacity))
            if sell_capacity < 0:
                orders.append(Order(symbol, my_ask, sell_capacity))
            return orders

        # 只在尾盘做“必要清仓”：
        # 1. 持仓超过动态上限
        # 2. 持仓方向与预测方向冲突
        end_ts = 1000000
        if ts < self.PEPPER_FORCE_LIQ_TS:
            phase = (ts - self.PEPPER_CLEAR_START_TS) / max(1, self.PEPPER_FORCE_LIQ_TS - self.PEPPER_CLEAR_START_TS)
            inventory_cap = int(round(80 - 45 * phase))  # 80 -> 35
        else:
            phase = (ts - self.PEPPER_FORCE_LIQ_TS) / max(1, end_ts - self.PEPPER_FORCE_LIQ_TS)
            inventory_cap = int(round(35 - 27 * phase))  # 35 -> 8

        inventory_cap = max(8, min(self.PEPPER_LIMIT, inventory_cap))
        target_pos = int(round(predicted_change * 18))
        target_pos = max(-inventory_cap, min(inventory_cap, target_pos))

        if current_position * predicted_change < 0:
            target_pos = int(round(predicted_change * 10))
            target_pos = max(-inventory_cap, min(inventory_cap, target_pos))

        est_pos = current_position

        if est_pos < target_pos:
            taker_buy_margin = 0.5 if predicted_change > 1.0 else 0.0
            need_buy = target_pos - est_pos
            for ask_price, a_vol in sorted(order_depth.sell_orders.items()):
                if need_buy <= 0:
                    break
                if ask_price > (adjusted_fv + taker_buy_margin):
                    break
                vol_to_buy = min(-a_vol, need_buy, self.PEPPER_LIMIT - est_pos)
                if vol_to_buy > 0:
                    orders.append(Order(symbol, ask_price, vol_to_buy))
                    est_pos += vol_to_buy
                    need_buy -= vol_to_buy

        if est_pos > target_pos:
            need_sell = est_pos - target_pos
            for bid_price, b_vol in sorted(order_depth.buy_orders.items(), reverse=True):
                if need_sell <= 0:
                    break
                if bid_price < (adjusted_fv + 1.5):
                    break
                vol_to_sell = min(b_vol, need_sell, est_pos + self.PEPPER_LIMIT)
                if vol_to_sell > 0:
                    orders.append(Order(symbol, bid_price, -vol_to_sell))
                    est_pos -= vol_to_sell
                    need_sell -= vol_to_sell

        my_bid = min(best_bid + 1, math.floor(adjusted_fv))
        my_ask = max(best_ask, math.ceil(adjusted_fv + 1.5))

        if est_pos > target_pos:
            if est_pos > inventory_cap:
                my_ask = min(my_ask, best_ask - 1)
            else:
                my_ask = min(my_ask, best_ask)
        elif est_pos < target_pos:
            if predicted_change > 1.0:
                my_bid = min(best_bid + 2, math.floor(adjusted_fv + 1.0))
            else:
                my_bid = min(best_bid + 1, math.floor(adjusted_fv))

        if est_pos < 0 and predicted_change >= 0:
            my_bid = best_ask

        my_bid = min(my_bid, best_ask - 1)
        my_ask = max(my_ask, best_bid + 1)

        remain_to_buy = max(0, target_pos - est_pos)
        remain_to_sell = max(0, est_pos - target_pos)

        if remain_to_buy > 0 and my_bid < best_ask:
            orders.append(Order(symbol, my_bid, remain_to_buy))
        if remain_to_sell > 0 and my_ask > best_bid:
            orders.append(Order(symbol, my_ask, -remain_to_sell))

        return orders