## Scalability Summary

| dataset | model | method | distribution | workers | mean_speedup | std_speedup | mean_efficiency | std_efficiency | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cifar10 | resnet18 | adalocalsgd | IID | 2 | 1 | 0 | 1 | 0 | 3 |
| cifar10 | resnet18 | adalocalsgd | IID | 4 | 0.6407 | 0.2547 | 0.3204 | 0.1273 | 3 |
| cifar10 | resnet18 | adalocalsgd | IID | 8 | 0.9846 | 0.0514 | 0.2461 | 0.0128 | 3 |
| cifar10 | resnet18 | adalocalsgd | IID | 16 | 0.9631 | 0.0519 | 0.1204 | 0.0065 | 3 |
| cifar10 | resnet18 | adalocalsgd | Non-IID | 2 | 1 | 0 | 1 | 0 | 3 |
| cifar10 | resnet18 | adalocalsgd | Non-IID | 4 | 0.7412 | 0.3168 | 0.3706 | 0.1584 | 3 |
| cifar10 | resnet18 | adalocalsgd | Non-IID | 8 | 0.9799 | 0.0078 | 0.245 | 0.002 | 3 |
| cifar10 | resnet18 | adalocalsgd | Non-IID | 16 | 0.9303 | 0.0279 | 0.1163 | 0.0035 | 3 |
| cifar10 | resnet18 | fedavg | IID | 2 | 1 | 0 | 1 | 0 | 3 |
| cifar10 | resnet18 | fedavg | IID | 4 | 0.8913 | 0.0742 | 0.4457 | 0.0371 | 3 |
| cifar10 | resnet18 | fedavg | IID | 8 | 1.0225 | 0.0411 | 0.2556 | 0.0103 | 3 |
| cifar10 | resnet18 | fedavg | IID | 16 | 1.0029 | 0.0379 | 0.1254 | 0.0047 | 3 |
| cifar10 | resnet18 | fedavg | Non-IID | 2 | 1 | 0 | 1 | 0 | 3 |
| cifar10 | resnet18 | fedavg | Non-IID | 4 | 0.8377 | 0.048 | 0.4189 | 0.024 | 3 |
| cifar10 | resnet18 | fedavg | Non-IID | 8 | 0.9803 | 0.0214 | 0.2451 | 0.0054 | 3 |
| cifar10 | resnet18 | fedavg | Non-IID | 16 | 0.9746 | 0.0089 | 0.1218 | 0.0011 | 3 |
| cifar10 | resnet18 | local_100 | IID | 2 | 1 | 0 | 1 | 0 | 3 |
| cifar10 | resnet18 | local_100 | IID | 4 | 0.5906 | 0.0867 | 0.2953 | 0.0434 | 3 |
| cifar10 | resnet18 | local_100 | IID | 8 | 1.0024 | 0.031 | 0.2506 | 0.0077 | 3 |
| cifar10 | resnet18 | local_100 | IID | 16 | 1.0423 | 0.029 | 0.1303 | 0.0036 | 3 |
| cifar10 | resnet18 | local_100 | Non-IID | 2 | 1 | 0 | 1 | 0 | 3 |
| cifar10 | resnet18 | local_100 | Non-IID | 4 | 0.5577 | 0.0102 | 0.2788 | 0.0051 | 3 |
| cifar10 | resnet18 | local_100 | Non-IID | 8 | 1.0117 | 0.0186 | 0.2529 | 0.0046 | 3 |
| cifar10 | resnet18 | local_100 | Non-IID | 16 | 1.0161 | 0.0179 | 0.127 | 0.0022 | 3 |
