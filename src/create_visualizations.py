"""
Script to generate multi‑dimensional data visualizations for the
CMP_SC‑8630 data visualization assignment.  The script loads three
real‑world datasets related to climate and hydrology and produces
visualizations that explore patterns across multiple variables and
dimensions.  The resulting figures are saved to the ``output``
directory.  The datasets used here include:

* ``weather_data.csv`` – daily weather observations for multiple
  cities in New Zealand (2016–2017) containing temperature,
  humidity, wind, pressure and precipitation variables.  Source:
  mosaicData package within the Rdatasets collection.
* ``global_temp.csv`` – NASA Goddard Institute for Space Studies
  (GISTEMP) global land–ocean temperature anomalies from 1880 to
  2025.  Monthly anomalies relative to the 1951–1980 baseline are
  provided.  Source: NASA GISS via data.giss.nasa.gov.
* ``minnesota_weather.csv`` – monthly weather summary for six
  Minnesota agricultural sites (1927–1936) including cooling and
  heating degree days, precipitation and temperature extremes.
  Source: agridat package within Rdatasets.

The visualizations include heatmaps, scatter plots and line charts
to illustrate how variables such as temperature, humidity and
precipitation vary over time and across different locations.
"""

import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def ensure_output_dir(path: str) -> None:
    """Ensure that the output directory exists."""
    os.makedirs(path, exist_ok=True)


def plot_weather_heatmap(df: pd.DataFrame, outdir: str) -> str:
    """Create a heatmap of average temperature by city and month.

    Parameters
    ----------
    df : pandas.DataFrame
        Weather data with columns ``city``, ``month`` and ``avg_temp``.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    monthly = df.groupby(['city', 'month'])['avg_temp'].mean().reset_index()
    pivot = monthly.pivot(index='city', columns='month', values='avg_temp')
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(pivot, cmap='coolwarm', annot=True, fmt='.1f',
                cbar_kws={'label': 'Average temperature'}, ax=ax)
    ax.set_title('Average monthly temperature by city')
    ax.set_xlabel('Month')
    ax.set_ylabel('City')
    plt.tight_layout()
    out_path = os.path.join(outdir, 'weather_heatmap.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_weather_scatter(df: pd.DataFrame, outdir: str) -> str:
    """Create a scatter plot exploring relationships between humidity,
    temperature and precipitation.

    Each point represents a daily observation.  The x‑axis shows
    average humidity, the y‑axis shows average temperature in Fahrenheit,
    the marker size encodes precipitation and colour encodes the city.
    Separate legends are provided for city and precipitation to avoid
    overlap.

    Parameters
    ----------
    df : pandas.DataFrame
        Weather data with columns ``avg_humidity``, ``avg_temp``,
        ``precip`` and ``city``.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    import matplotlib.lines as mlines

    df = df.copy()
    df['precip'] = pd.to_numeric(df['precip'], errors='coerce').fillna(0.0)

    size_range = (20, 300)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df, x='avg_humidity', y='avg_temp', hue='city',
                    size='precip', sizes=size_range, alpha=0.65, legend=False, ax=ax)

    cities = df['city'].unique()
    palette = sns.color_palette(n_colors=len(cities))
    city_handles = [
        mlines.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=palette[i], markersize=8, label=c)
        for i, c in enumerate(cities)
    ]
    legend1 = ax.legend(handles=city_handles, loc='upper left',
                        bbox_to_anchor=(1.02, 1.0), title='City')
    ax.add_artist(legend1)

    precip_max = df['precip'].max()
    precip_vals = np.linspace(0, precip_max, 4)
    precip_handles = [
        plt.scatter([], [], s=float(np.interp(v, [0, precip_max], size_range)),
                    color='gray', alpha=0.65, label=f'{v:.2f}"')
        for v in precip_vals
    ]
    ax.legend(handles=precip_handles, loc='lower left',
              bbox_to_anchor=(1.02, 0.0), title='Precipitation')

    ax.set_xlabel('Average relative humidity (%)')
    ax.set_ylabel('Average temperature (°F)')
    ax.set_title('Daily weather: temperature vs humidity with precipitation (size)')
    plt.tight_layout()
    out_path = os.path.join(outdir, 'weather_scatter.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_global_temp_heatmap(df: pd.DataFrame, outdir: str) -> str:
    """Create a heatmap of global temperature anomalies by year and month.

    Parameters
    ----------
    df : pandas.DataFrame
        Global temperature anomalies where rows correspond to years and
        columns to months (Jan–Dec).  The DataFrame should include
        numeric values for anomalies.  Missing values are allowed and
        will appear as blank cells.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    month_map = {m: i + 1 for i, m in enumerate(months)}

    long_df = df.melt(id_vars=['Year'], value_vars=months,
                      var_name='Month', value_name='Anomaly')
    long_df['MonthNum'] = long_df['Month'].map(month_map)

    pivot = long_df.pivot(index='Year', columns='MonthNum', values='Anomaly')
    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(pivot, cmap='coolwarm', vmin=-1.5, vmax=1.5,
                cbar_kws={'label': 'Temperature anomaly (°C relative to 1951–1980)'},
                linewidths=0, linecolor='white', ax=ax)

    ax.set_xticks(np.arange(12) + 0.5)
    ax.set_xticklabels(months, rotation=45)
    ytick_step = max(1, len(pivot) // 15)
    ax.set_yticks(np.arange(0, len(pivot), ytick_step) + 0.5)
    ax.set_yticklabels(pivot.index[::ytick_step], rotation=0)
    ax.set_title('Global land–ocean temperature anomalies (1880–2025)')
    ax.set_xlabel('Month')
    ax.set_ylabel('Year')
    plt.tight_layout()
    out_path = os.path.join(outdir, 'global_temp_heatmap.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_minnesota_precip_line(df: pd.DataFrame, outdir: str) -> str:
    """Create a line chart of monthly precipitation by site over time.

    This figure shows how precipitation varies across the six Minnesota
    sites from 1927 to 1936.  Each line corresponds to a site and
    month; values are aggregated by year and month.

    Parameters
    ----------
    df : pandas.DataFrame
        Minnesota weather data with columns ``site``, ``year``, ``mo`` (month) and
        ``precip``.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    df = df.copy()
    df['date'] = pd.to_datetime({'year': df['year'], 'month': df['mo'], 'day': 1})

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=df, x='date', y='precip', hue='site', ax=ax)
    ax.set_title('Monthly precipitation by Minnesota site (1927–1936)')
    ax.set_xlabel('Year')
    ax.set_ylabel('Precipitation (inches)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Site')
    plt.tight_layout()
    out_path = os.path.join(outdir, 'minnesota_precip_line.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def main() -> List[str]:
    """Run all visualizations and return a list of generated file paths."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    out_dir = os.path.join(base_dir, "output")
    ensure_output_dir(out_dir)
    figures: List[str] = []

    # Load and plot weather data
    weather_path = os.path.join(data_dir, "weather_data.csv")
    weather_df = pd.read_csv(weather_path)
    # Plot heatmap and scatter
    figures.append(plot_weather_heatmap(weather_df, out_dir))
    figures.append(plot_weather_scatter(weather_df, out_dir))

    # Load and plot global temperature anomalies
    global_path = os.path.join(data_dir, "global_temp.csv")
    global_df = pd.read_csv(global_path, skiprows=1)
    # Replace *** with NA and convert to numeric
    global_df = global_df.replace("***", pd.NA)
    for col in global_df.columns[1:]:
        global_df[col] = pd.to_numeric(global_df[col], errors="coerce")
    figures.append(plot_global_temp_heatmap(global_df, out_dir))

    # Load and plot Minnesota weather data
    minn_path = os.path.join(data_dir, "minnesota_weather.csv")
    minn_df = pd.read_csv(minn_path)
    figures.append(plot_minnesota_precip_line(minn_df, out_dir))
    return figures


if __name__ == "__main__":
    generated = main()
    print("Generated figures:")
    for path in generated:
        print(path)