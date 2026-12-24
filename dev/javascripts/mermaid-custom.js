async function renderCustomMermaid() {
  if (typeof mermaid === "undefined") return;

  const isDark = document.body.getAttribute("data-md-color-scheme") === "slate";

  mermaid.initialize({
    startOnLoad: false,
    theme: "base",
    flowchart: {
      htmlLabels: true,
      curve: "linear",
      padding: 16,
      nodeSpacing: 45,
      rankSpacing: 48,
      useMaxWidth: true
    },
    themeVariables: isDark
      ? {
          fontFamily: "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
          fontSize: "14px",
          primaryColor: "#1e293b",
          primaryTextColor: "#f8fafc",
          primaryBorderColor: "#2dd4bf",
          lineColor: "#94a3b8",
          secondaryColor: "#0f172a",
          tertiaryColor: "#1e293b",
          clusterBkg: "#0f172a",
          clusterBorder: "#334155",
          edgeLabelBackground: "#1e293b"
        }
      : {
          fontFamily: "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
          fontSize: "14px",
          primaryColor: "#f8fafc",
          primaryTextColor: "#0f172a",
          primaryBorderColor: "#0d9488",
          lineColor: "#475569",
          secondaryColor: "#f0fdfa",
          tertiaryColor: "#fffbeb",
          clusterBkg: "#f1f5f9",
          clusterBorder: "#cbd5e1",
          edgeLabelBackground: "#ffffff"
        }
  });

  document.querySelectorAll("pre.mermaid-custom > code").forEach((codeBlock) => {
    const pre = codeBlock.parentElement;
    const div = document.createElement("div");
    div.className = "mermaid-custom";
    div.dataset.source = codeBlock.textContent;
    div.textContent = codeBlock.textContent;
    pre.replaceWith(div);
  });

  document.querySelectorAll("div.mermaid-custom").forEach((div) => {
    if (div.dataset.source) {
      div.removeAttribute("data-processed");
      div.textContent = div.dataset.source;
    }
  });

  await mermaid.run({
    querySelector: "div.mermaid-custom"
  });

  document.querySelectorAll("div.mermaid-custom svg").forEach((svg) => {
    // 1. Pad subgraph headers cleanly inside top-left corner
    svg.querySelectorAll(".cluster").forEach((cluster) => {
      const rect = cluster.querySelector("rect");
      const label = cluster.querySelector(".cluster-label");
      if (rect && label) {
        const boxX = parseFloat(rect.getAttribute("x") || "0");
        const boxY = parseFloat(rect.getAttribute("y") || "0") - 14;
        const boxH = parseFloat(rect.getAttribute("height") || "0") + 14;
        rect.setAttribute("y", String(boxY));
        rect.setAttribute("height", String(boxH));
        label.setAttribute("transform", `translate(${boxX + 12}, ${boxY + 8})`);
      }
    });

    // 2. Locate decision diamonds by node ID (CHECK, CMP) or polygon/path shape via getBBox()
    const diamonds = [];
    svg.querySelectorAll(".node").forEach((node) => {
      const isDiamondId = /-(CHECK|CMP)-/.test(node.id);
      const hasPoly = Boolean(node.querySelector("polygon"));
      if (!isDiamondId && !hasPoly) return;

      const bbox = node.getBBox();
      const transform = node.getAttribute("transform") || "";
      const m = transform.match(/translate\(([-\d.]+)[,\s]+([-\d.]+)\)/);
      const tx = m ? parseFloat(m[1]) : 0;
      const ty = m ? parseFloat(m[2]) : 0;

      diamonds.push({
        cx: tx + bbox.x + bbox.width / 2,
        cy: ty + bbox.y + bbox.height / 2,
        leftX: tx + bbox.x,
        rightX: tx + bbox.x + bbox.width,
        topY: ty + bbox.y,
        bottomY: ty + bbox.y + bbox.height
      });
    });

    // 3. Snap side-exiting links from diamonds to their exact left/right corners
    svg.querySelectorAll(".edgePaths path").forEach((path) => {
      const d = path.getAttribute("d");
      if (!d) return;
      const nums = d.match(/-?\d+(\.\d+)?/g)?.map(Number);
      if (!nums || nums.length < 4) return;

      const sx = nums[0];
      const sy = nums[1];
      const ex = nums[nums.length - 2];
      const ey = nums[nums.length - 1];

      const dia = diamonds.find(
        (b) =>
          sx >= b.leftX - 24 &&
          sx <= b.rightX + 24 &&
          sy >= b.topY - 24 &&
          sy <= b.bottomY + 24 &&
          ey > b.cy
      );
      if (!dia || Math.abs(ex - dia.cx) < 20) return;

      const cornerX = ex < dia.cx ? dia.leftX : dia.rightX;
      const cornerY = dia.cy;
      if (Number.isFinite(cornerX) && Number.isFinite(cornerY)) {
        path.setAttribute("d", `M${cornerX},${cornerY} L${ex},${cornerY} L${ex},${ey}`);
      }
    });
  });
}

document$.subscribe(renderCustomMermaid);

const observer = new MutationObserver((mutations) => {
  if (mutations.some((m) => m.attributeName === "data-md-color-scheme")) {
    renderCustomMermaid();
  }
});
observer.observe(document.body, { attributes: true });
