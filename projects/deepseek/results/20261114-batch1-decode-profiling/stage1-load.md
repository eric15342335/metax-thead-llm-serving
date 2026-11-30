# Stage 1: DeepSeek V4 Flash 0731 W8A8 load

On 14 November 2026, the instance at SSH port 32344 was inspected at 01:16 UTC+8. Host uptime reported 137 days and 11 minutes; this is host uptime, not proof that the instance container survived the restart. free -g reported 2,015 GiB total, 72 GiB used, and 1,932 GiB available. All eight C550 GPUs were available, at 0% utilization and 858/65,536 MiB each. MACA was 3.8.2.6 and the kernel driver was 3.8.30. The container memory limit was 1,399 GiB.

The /root/deepseek-w8a8 directory and dsctl.sh existed. Two prior RAM-stage directories remained, but no RAM keeper was alive and the server was down. Neither old directory was reused or removed.

A fresh RAM stage started at 01:16:50 and reported READY at 01:19:53, after 183 seconds as observed by the controller. The authorized profile source was staged without model-file integrity verification. Keeper PID 7788 holds /root/deepseek-w8a8/model-ram-deepseek-v4-flash-0731-w8a8-20261114-011650 and was alive after the test. The staging log is /root/deepseek-w8a8/logs/ram-stage-deepseek-v4-flash-0731-w8a8-20261114-011650.log.

The profile-only command MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh start reused that RAM stage. It started at 01:20:05 and reported healthy at 01:22:40, after 155 seconds. Its log reported weight loading in 52.68 seconds. API server PID 12054 listens on 127.0.0.1:8000, with the requested model, tensor parallelism 8, and profile settings. The server log is /root/deepseek-w8a8/logs/vllm-20261114-012005.log.

The controller's short chat test asked “What is 17*23-19*7? Reply with the number only.” The reply was 258, with finish reason stop; the test passed at 01:22:52. Status then showed the server UP and the keeper READY. Each GPU reported 63,535/65,536 MiB used, and container RAM usage was 383 GiB. Both processes were left running.

The host did not have ss, so the server PID was confirmed with ps and the loopback port through the server command and healthy API status. No staging or serving failure was observed.
