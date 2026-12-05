import { useEffect, useId, useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { CheckIcon, ChevronIcon } from "./Icons";

export type SelectOption = { value: number; label: string };

type Position = { left: number; width: number; top?: number; bottom?: number; up: boolean };

/**
 * Small custom listbox used in place of a native <select>.
 *
 * A native select popup cannot be animated or styled, which is why the top-k
 * control felt abrupt next to the rest of the interface: the trigger changed
 * state instantly and the list appeared with no transition. This keeps the
 * accessible combobox semantics (listbox/option roles, arrow keys, Home/End,
 * Escape) while the popup fades and lifts into place and each option fades in
 * with a short stagger.
 *
 * The popup renders in a portal because the composer card clips its overflow to
 * keep its rounded corners; positioned inside the card the list was cut off.
 * It flips above the trigger when there is no room below.
 */
export function SelectMenu({
  label,
  value,
  options,
  onChange,
  ariaLabel,
}: {
  label: string;
  value: number;
  options: SelectOption[];
  onChange: (value: number) => void;
  ariaLabel: string;
}) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const [position, setPosition] = useState<Position | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const labelId = useId();
  const valueId = useId();
  const current = options.find((option) => option.value === value) ?? options[0];

  const measure = () => {
    const rect = triggerRef.current?.getBoundingClientRect();
    if (!rect) return;
    const gap = 6;
    const width = Math.max(rect.width, 108);
    const height = options.length * 34 + 12;
    const spaceBelow = window.innerHeight - rect.bottom - gap;
    const up = spaceBelow < height && rect.top - gap > spaceBelow;
    setPosition({
      left: Math.min(Math.max(8, rect.right - width), window.innerWidth - width - 8),
      width,
      ...(up ? { bottom: window.innerHeight - rect.top + gap } : { top: rect.bottom + gap }),
      up,
    });
  };

  const openMenu = () => {
    setActive(Math.max(0, options.findIndex((option) => option.value === value)));
    measure();
    setOpen(true);
  };

  const close = (refocus = false) => {
    setOpen(false);
    if (refocus) triggerRef.current?.focus();
  };

  // Dismiss on click/tap outside the control, and stay anchored on scroll/resize.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node;
      if (rootRef.current?.contains(target) || listRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onViewportChange = () => setOpen(false);
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("scroll", onViewportChange, true);
    window.addEventListener("resize", onViewportChange);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("scroll", onViewportChange, true);
      window.removeEventListener("resize", onViewportChange);
    };
  }, [open]);

  const commit = (index: number) => {
    const option = options[index];
    if (option) onChange(option.value);
    close(true);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    switch (event.key) {
      case "ArrowDown":
      case "ArrowUp": {
        event.preventDefault();
        if (!open) {
          openMenu();
          return;
        }
        const step = event.key === "ArrowDown" ? 1 : -1;
        setActive((index) => (index + step + options.length) % options.length);
        break;
      }
      case "Home":
        if (open) {
          event.preventDefault();
          setActive(0);
        }
        break;
      case "End":
        if (open) {
          event.preventDefault();
          setActive(options.length - 1);
        }
        break;
      case "Enter":
      case " ":
        event.preventDefault();
        if (open) commit(active);
        else openMenu();
        break;
      case "Escape":
        if (open) {
          event.preventDefault();
          close(true);
        }
        break;
      case "Tab":
        if (open) setOpen(false);
        break;
      default:
        break;
    }
  };

  const listStyle: CSSProperties = position
    ? {
        left: position.left,
        width: position.width,
        ...(position.up ? { bottom: position.bottom } : { top: position.top }),
      }
    : { visibility: "hidden" };

  return (
    <div className="select-menu" ref={rootRef}>
      <span className="select-label" id={labelId}>
        {label}
      </span>
      <div className="select-anchor">
        <button
          ref={triggerRef}
          type="button"
          className={`select-trigger ${open ? "open" : ""}`}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-labelledby={`${labelId} ${valueId}`}
          onClick={() => (open ? close() : openMenu())}
          onKeyDown={onKeyDown}
        >
          <span className="select-value" id={valueId}>
            {current?.label}
          </span>
          <ChevronIcon
            className={`select-chevron ${open ? "open" : ""}`}
            width={12}
            height={12}
          />
        </button>
        {open &&
          createPortal(
            <div
              ref={listRef}
              className={`select-list ${position?.up ? "up" : ""}`}
              style={listStyle}
              role="listbox"
              aria-label={ariaLabel}
              aria-activedescendant={`${valueId}-option-${active}`}
            >
              {options.map((option, index) => (
                <button
                  key={option.value}
                  id={`${valueId}-option-${index}`}
                  type="button"
                  role="option"
                  aria-selected={option.value === value}
                  className={`select-option ${index === active ? "active" : ""} ${
                    option.value === value ? "selected" : ""
                  }`}
                  style={{ animationDelay: `${index * 22}ms` }}
                  onPointerEnter={() => setActive(index)}
                  onClick={() => commit(index)}
                >
                  <span>{option.label}</span>
                  {option.value === value && <CheckIcon width={13} height={13} />}
                </button>
              ))}
            </div>,
            document.body,
          )}
      </div>
    </div>
  );
}
