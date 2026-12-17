#!/usr/bin/env bash
# Thermals. WSL2 often hides CPU sensors; GPU always works via nvidia-smi.
echo "--- GPU ---"
nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm \
  --format=csv,noheader 2>/dev/null \
  | awk -F', ' '{printf "  %s  util %s  power %s / %s  clock %s of %s\n",$1,$2,$3,$4,$5,$6}'

echo "  throttling now:"
nvidia-smi --query-gpu=clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown \
  --format=csv,noheader 2>/dev/null \
  | awk -F', ' '{printf "    sw-thermal %s | hw-thermal %s | power-brake %s\n",$1,$2,$3}' \
  || echo "    (not reported under WSL)"

echo "--- CPU / chassis ---"
found=0
for z in /sys/class/thermal/thermal_zone*; do
  [ -r "$z/temp" ] || continue
  t=$(cat "$z/temp" 2>/dev/null) || continue
  [ "$t" -gt 1000 ] 2>/dev/null && { printf "  %s: %.1f C\n" "$(cat $z/type 2>/dev/null)" "$(echo "$t/1000"|bc -l)"; found=1; }
done
command -v sensors >/dev/null && { sensors 2>/dev/null | grep -E "Core|Package|Tctl" | head -5; found=1; }
[ "$found" -eq 0 ] && echo "  WSL2 does not expose CPU sensors - read them in Windows (Task Manager, HWiNFO)"
