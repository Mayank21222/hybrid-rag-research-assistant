import { useEffect, useLayoutEffect, useState } from "react";
import type { RefObject } from "react";

export type IndicatorRect = { x: number; y: number; w: number; h: number };

/**
 * Tracks the position of the active item inside a container so a single
 * animated pill can slide between options instead of two backgrounds
 * cross-fading. Measurements use `offset*` so they are relative to the
 * container's padding box, which is what an absolutely positioned indicator
 * needs.
 *
 * `ready` stays false for the first frame so callers can suppress the slide on
 * mount and only animate later changes.
 */
export function useSlidingIndicator(
  containerRef: RefObject<HTMLElement | null>,
  activeSelector: string,
  activeKey: string | number,
) {
  const [rect, setRect] = useState<IndicatorRect | null>(null);
  const [ready, setReady] = useState(false);

  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const measure = () => {
      const active = container.querySelector<HTMLElement>(activeSelector);
      if (!active) return;
      setRect({
        x: active.offsetLeft,
        y: active.offsetTop,
        w: active.offsetWidth,
        h: active.offsetHeight,
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    window.addEventListener("resize", measure);
    document.fonts?.ready.then(measure).catch(() => undefined);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [containerRef, activeSelector, activeKey]);

  useEffect(() => {
    if (!rect || ready) return;
    const frame = requestAnimationFrame(() => setReady(true));
    return () => cancelAnimationFrame(frame);
  }, [rect, ready]);

  return { rect, ready };
}
