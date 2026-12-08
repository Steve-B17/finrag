import { useEffect, useState } from "react";
import { BarChart3, MessagesSquare, Moon, Sparkles, Sun } from "lucide-react";
import Workspace from "./Workspace";
import Benchmarks from "./Benchmarks";

export default function App() {
  const [view, setView] = useState<"chat" | "eval">("chat");
  const [dark, setDark] = useState(() =>
    document.documentElement.classList.contains("dark"),
  );
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("theme", dark ? "dark" : "light");
    } catch {
      /* private mode */
    }
  }, [dark]);

  const tab = (v: "chat" | "eval") =>
    `flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-sm font-medium transition ${
      view === v ? "bg-surface text-fg shadow-sm" : "text-muted hover:text-fg"
    }`;
  return (
    <div className="h-full flex flex-col">
      <header className="h-14 shrink-0 bg-surface/80 backdrop-blur border-b border-line flex items-center justify-between px-5">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-brand grid place-items-center text-brand-fg shadow">
            <Sparkles size={16} />
          </div>
          <span className="font-semibold tracking-tight">FinRAG</span>
          <span className="hidden sm:inline text-xs text-muted">
            Financial document analyst
          </span>
        </div>
        <nav className="flex gap-1 p-1 rounded-xl bg-soft">
          <button className={tab("chat")} onClick={() => setView("chat")}>
            <MessagesSquare size={15} />
            Workspace
          </button>
          <button className={tab("eval")} onClick={() => setView("eval")}>
            <BarChart3 size={15} />
            Evaluation
          </button>
        </nav>
        <button
          onClick={() => setDark(!dark)}
          title={dark ? "Switch to light mode" : "Switch to dark mode"}
          className="w-9 h-9 grid place-items-center rounded-xl bg-soft text-muted hover:text-fg transition"
        >
          {dark ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </header>
      {/* both views stay mounted so chat history survives tab switches */}
      <div className={`flex-1 min-h-0 ${view === "chat" ? "" : "hidden"}`}>
        <Workspace />
      </div>
      <div
        className={`flex-1 min-h-0 overflow-y-auto ${view === "eval" ? "" : "hidden"}`}
      >
        <Benchmarks dark={dark} />
      </div>
    </div>
  );
}
