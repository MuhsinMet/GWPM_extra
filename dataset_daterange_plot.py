import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime
import numpy as np

# Define dataset and availability time periods with missing ranges
datasets = {
    "ECMWF IFS Hindcast": {
        "Relative Humidity": ("2007-01-01", "2025-04-21", [
            ("2007-01-21", "2007-02-09"), ("2007-02-21", "2007-03-09"), ("2007-04-02", "2007-04-19"),
            ("2009-09-21", "2009-10-09"), ("2010-01-11", "2010-02-28"), ("2010-04-02", "2010-04-30"),
            ("2012-02-21", "2012-03-09"), ("2014-04-21", "2014-05-09"), ("2016-02-21", "2016-03-09"),
            ("2016-07-21", "2016-08-09"), ("2016-12-21", "2017-01-09"), ("2017-03-21", "2017-04-09"),
            ("2017-04-21", "2017-05-09"), ("2017-10-11", "2017-10-31"), ("2019-01-21", "2019-02-19")
        ]),
        "Temperature": ("2007-01-01", "2025-04-21", [
            ("2016-12-21", "2017-01-09"), ("2017-03-21", "2017-04-09"),
            ("2017-04-21", "2017-05-09"), ("2017-10-11", "2017-10-31")
        ]),
        "Wind": ("2007-01-01", "2025-04-21", [
            ("2011-05-11", "2011-05-31"), ("2015-10-02", "2015-10-19"), ("2015-11-02", "2015-11-19"),
            ("2016-12-21", "2017-01-09"), ("2017-03-21", "2017-04-09"),
            ("2017-04-21", "2017-05-09"), ("2017-10-11", "2017-10-31")
        ]),
        "Precipitation": ("2007-01-01", "2025-04-21", [
            ("2017-03-21", "2017-04-09"), ("2017-04-21", "2017-05-09"), ("2017-10-11", "2017-10-31")
        ])
    },
    "ECMWF IFS Forecast": {
        "Relative Humidity": ("2024-09-01", "2025-04-21", [("2024-09-02", "2024-09-19")]),
        "Temperature": ("2024-08-14", "2025-04-21", []),
        "Wind": ("2024-09-19", "2025-04-21", []),
        "Precipitation": ("2024-08-14", "2025-04-21", [])
    },
    "ECMWF AIFS Forecast": {
        "Temperature": ("2024-08-15", "2025-04-21", []),
        "Wind": ("2024-09-19", "2025-04-18", []),
        "Precipitation": ("2024-08-15", "2025-04-21", [])
    },
    "GEFS": {
        "Relative Humidity": ("2024-02-08", "2025-04-21", []),
        "Temperature": ("2000-01-01", "2025-04-21", [("2019-12-21", "2024-02-07")]),
        "Wind": ("2024-02-08", "2025-04-21", []),
        "Precipitation": ("2000-01-01", "2025-04-21", [("2019-12-21", "2024-02-07")])
    },
    "ICON": {
        "Relative Humidity": ("2024-05-11", "2025-04-21", [("2024-11-29", "2025-01-06")]),
        "Temperature": ("2024-05-11", "2025-04-21", [("2024-11-29", "2025-01-06")]),
        "Wind": ("2024-05-11", "2025-04-21", [("2024-11-29", "2025-01-06")]),
        "Precipitation": ("2024-05-11", "2025-04-21", [("2024-11-30", "2025-01-06")])
    }
}

colors = {
    "Temperature": "firebrick",       # muted brownish
    "Precipitation": "slateblue",     # teal/cyan
    "Wind": "goldenrod",              # neutral grey
    "Relative Humidity": "teal"  # olive yellow
}



bg_colors = ["#f0f0f0", "#e0f7fa", "#f3e5f5", "#e8f5e9", "#fff3e0"]

fig, ax = plt.subplots(figsize=(14, 6))
y_labels = []
y_positions = []
y_offset = 0

plot_start_date = datetime.datetime(2000, 1, 1)
split_date = datetime.datetime(2024, 1, 1)
end_date = datetime.datetime(2025, 4, 30)

# Custom x-transform
compress_ratio = 4 / 5
expand_ratio = 10.5
white_gap_days = 10
white_gap_value = white_gap_days * expand_ratio

split_marker = (split_date - plot_start_date).days * compress_ratio

def custom_x_transform(date):
    if date < split_date:
        return (date - plot_start_date).days * compress_ratio
    else:
        return split_marker + white_gap_value + (date - split_date).days * expand_ratio

ax.set_xlim(custom_x_transform(plot_start_date), custom_x_transform(end_date))
legend_handles = []

for idx, (dataset, params) in enumerate(datasets.items()):
    ax.axhspan(y_offset - 0.5, y_offset + len(params) - 0.5, color=bg_colors[idx % len(bg_colors)], alpha=0.75)
    y_labels.append(dataset)
    y_positions.append(y_offset + 1.5)

    param_list = list(params.keys())[::-1]
    for i, param in enumerate(param_list):
        start, end, gaps = params[param]
        start_date = datetime.datetime.strptime(start, "%Y-%m-%d")
        end_date = datetime.datetime.strptime(end, "%Y-%m-%d")
        prev_date = start_date
        for gap_start, gap_end in gaps:
            gap_start = datetime.datetime.strptime(gap_start, "%Y-%m-%d")
            gap_end = datetime.datetime.strptime(gap_end, "%Y-%m-%d")
            ax.plot([custom_x_transform(prev_date), custom_x_transform(gap_start)],
                    [y_offset + 0.5 + i * 0.7, y_offset + 0.5 + i * 0.7],
                    color=colors[param], linewidth=7,
                    label=param if idx == 0 else "")
            prev_date = gap_end
        line, = ax.plot([custom_x_transform(prev_date), custom_x_transform(end_date)],
                        [y_offset + 0.5 + i * 0.7, y_offset + 0.5 + i * 0.7],
                        color=colors[param], linewidth=7,
                        label=param if idx == 0 else "")
        if idx == 0:
            legend_handles.append(line)
    y_offset += len(params) + 1

ax.set_yticks(y_positions)
ax.set_yticklabels(y_labels)

# Generate ticks
tick_positions = [custom_x_transform(datetime.datetime(y, 1, 1)) for y in range(2000, 2024, 4)]
tick_labels = [str(y) for y in range(2000, 2024, 4)]

months = list(range(1, 13, 2))
years = [2024, 2025]
for year in years:
    for month in months:
        d = datetime.datetime(year, month, 1)
        if d <= end_date:
            tick_positions.append(custom_x_transform(d))
            tick_labels.append(d.strftime("%Y-%m"))

ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=45)

# Add white space gap to simulate split at 2024-01-01
ax.axvspan(split_marker, split_marker + white_gap_value, color="white", zorder=10)
ax.axvline(split_marker, color="black", linewidth=1.5, zorder=11)
ax.axvline(split_marker + white_gap_value, color="black", linewidth=1.5, zorder=11)

fig.legend(
    handles=list(reversed(legend_handles)),
    loc="lower center",
    bbox_to_anchor=(0.5, -0.07),
    ncol=4,
    frameon=False
)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
output_dir = "/mnt/datawaha/hyex/puthiyma/OUTPUT/Other"
plt.savefig(f"{output_dir}/dataset_daterange_plot.png", dpi=300, bbox_inches='tight')
print (f"Figure saved to {output_dir}/dataset_daterange_plot.png")
