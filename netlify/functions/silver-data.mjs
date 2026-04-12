export default async (req) => {
  const url = new URL(req.url);
  const range = url.searchParams.get("range") || "5y";
  const interval = url.searchParams.get("interval") || "1d";

  const yahooUrl = `https://query1.finance.yahoo.com/v8/finance/chart/SI=F?range=${range}&interval=${interval}`;

  try {
    const resp = await fetch(yahooUrl, {
      headers: {
        "User-Agent": "Mozilla/5.0 (compatible; SilverPredictor/1.0)",
      },
    });

    if (!resp.ok) {
      return Response.json(
        { error: `Yahoo Finance returned ${resp.status}` },
        { status: 502 }
      );
    }

    const data = await resp.json();
    const result = data.chart?.result?.[0];
    if (!result) {
      return Response.json({ error: "No data returned" }, { status: 502 });
    }

    const timestamps = result.timestamp || [];
    const closes = result.indicators?.quote?.[0]?.close || [];

    // Filter out nulls and build clean arrays
    const prices = [];
    for (let i = 0; i < timestamps.length; i++) {
      if (closes[i] != null) {
        prices.push({ t: timestamps[i] * 1000, p: Math.round(closes[i] * 100) / 100 });
      }
    }

    return Response.json({ prices }, {
      headers: { "Cache-Control": "public, max-age=3600" },
    });
  } catch (err) {
    return Response.json({ error: err.message }, { status: 500 });
  }
};

export const config = {
  path: "/api/silver-data",
};
