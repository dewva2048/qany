import { Action, ActionPanel, Icon, List, getPreferenceValues } from "@raycast/api";
import { useEffect, useRef, useState } from "react";
import {
  DaemonUnavailable,
  Kind,
  Result,
  SearchData,
  humanSize,
  listWorkspaces,
  location,
  search,
  snippetParts,
} from "./qany";

interface Mode {
  id: string;
  title: string;
  kind: Kind;
  deep: boolean;
  help: string;
}

const SCOPE = "対象は、qany に登録したフォルダの中だけです。";

const MODES: Mode[] = [
  {
    id: "hybrid",
    title: "ハイブリッド検索",
    kind: "hybrid",
    deep: false,
    help: "全文検索と意味検索の両方で文書の中身を探し、2 つの順位を統合します。文章でもキーワードでも探せます。",
  },
  {
    id: "hybrid-deep",
    title: "ハイブリッド検索(深いモード)",
    kind: "hybrid",
    deep: true,
    help: "ハイブリッド検索の上位を、クエリと本文を一緒に読むモデル(再ランキング)で並べ直します。似た文書が多いときに正確になりますが、1 回に 1 秒以上かかります。",
  },
  {
    id: "text",
    title: "全文検索",
    kind: "text",
    deep: false,
    help: "入力した語をそのまま含む文書を探します。空白で区切ると、すべての語を含む文書が対象です。",
  },
  {
    id: "semantic",
    title: "意味検索",
    kind: "semantic",
    deep: false,
    help: "言葉が一致しなくても、意味が近い文書を探します。別の言語で書かれた文書も探せます。",
  },
  {
    id: "name",
    title: "ファイル名検索",
    kind: "name",
    deep: false,
    help: "ファイルやフォルダの名前で探します。中身を読めない形式(画像など)も対象です。",
  },
];

type State =
  | { status: "idle" }
  | { status: "loading"; previous: Result[] }
  | { status: "done"; data: SearchData }
  | { status: "no-daemon" }
  | { status: "error"; message: string };

// Markdown that would change how a snippet is displayed.
function escapeMarkdown(text: string): string {
  return text.replace(/([\\`*_{}[\]<>#|~])/g, "\\$1");
}

function detailMarkdown(result: Result): string {
  const body = snippetParts(result.match.snippet)
    .map((part) => (part.matched ? `**${escapeMarkdown(part.text)}**` : escapeMarkdown(part.text)))
    .join("");
  return result.match.heading ? `### ${escapeMarkdown(result.match.heading)}\n\n${body}` : body;
}

interface Switcher {
  names: string[];
  current: string | null;
  choose: (name: string) => void;
}

// Switches the workspace for this window only; the Switch Workspace command changes the default.
function WorkspaceMenu({ switcher }: { switcher: Switcher }) {
  if (switcher.names.length < 2) return null;
  return (
    <ActionPanel.Submenu
      title="ワークスペースを切り替える"
      icon={Icon.Tray}
      shortcut={{ modifiers: ["cmd", "shift"], key: "w" }}
    >
      {switcher.names.map((name) => (
        <Action
          key={name}
          title={name}
          icon={name === switcher.current ? Icon.CheckCircle : Icon.Circle}
          onAction={() => switcher.choose(name)}
        />
      ))}
    </ActionPanel.Submenu>
  );
}

function ResultItem({ result, kind, switcher }: { result: Result; kind: Kind; switcher: Switcher }) {
  const where = location(result);
  const ranks = Object.entries(result.ranks ?? {})
    .map(([name, rank]) => `${name} ${rank}`)
    .join("、");
  return (
    <List.Item
      title={result.name}
      icon={result.is_dir ? Icon.Folder : { fileIcon: result.path }}
      accessories={where && kind !== "name" ? [{ tag: where }] : []}
      detail={
        <List.Item.Detail
          markdown={kind === "name" ? undefined : detailMarkdown(result)}
          metadata={
            <List.Item.Detail.Metadata>
              <List.Item.Detail.Metadata.Label title="場所" text={result.path} />
              {where && kind !== "name" ? <List.Item.Detail.Metadata.Label title="一致した箇所" text={where} /> : null}
              {result.is_dir ? null : <List.Item.Detail.Metadata.Label title="サイズ" text={humanSize(result.size)} />}
              <List.Item.Detail.Metadata.Label title="更新日" text={result.modified.slice(0, 10)} />
              {result.source ? <List.Item.Detail.Metadata.Label title="登録フォルダ" text={result.source} /> : null}
              {ranks ? <List.Item.Detail.Metadata.Label title="各方式での順位" text={ranks} /> : null}
            </List.Item.Detail.Metadata>
          }
        />
      }
      actions={
        <ActionPanel>
          <Action.Open title="開く" target={result.path} />
          <Action.ShowInFinder path={result.path} />
          <Action.OpenWith path={result.path} shortcut={{ modifiers: ["cmd"], key: "o" }} />
          <Action.CopyToClipboard
            title="パスをコピー"
            content={result.path}
            shortcut={{ modifiers: ["cmd", "shift"], key: "c" }}
          />
          <WorkspaceMenu switcher={switcher} />
        </ActionPanel>
      }
    />
  );
}

export default function Command() {
  const { stateFile } = getPreferenceValues<{ stateFile?: string }>();
  const [query, setQuery] = useState("");
  const [modeId, setModeId] = useState(MODES[0].id);
  const [state, setState] = useState<State>({ status: "idle" });
  const shown = useRef<Result[]>([]);
  const mode = MODES.find((m) => m.id === modeId) ?? MODES[0];
  // undefined: follow the default chosen with `qany workspace use`.
  const [workspace, setWorkspace] = useState<string | undefined>(undefined);
  const [known, setKnown] = useState<{ names: string[]; fallback: string | null }>({ names: [], fallback: null });

  useEffect(() => {
    listWorkspaces(stateFile)
      .then((listing) => setKnown({ names: listing.workspaces, fallback: listing.default }))
      .catch(() => undefined);
  }, [stateFile]);
  const switcher: Switcher = { names: known.names, current: workspace ?? known.fallback, choose: setWorkspace };

  useEffect(() => {
    const text = query.trim();
    if (!text) {
      shown.current = [];
      setState({ status: "idle" });
      return;
    }
    const controller = new AbortController();
    setState({ status: "loading", previous: shown.current });
    // The deep mode takes over a second per search, so wait for a longer pause in typing.
    const timer = setTimeout(
      async () => {
        try {
          const data = await search({
            query: text,
            kind: mode.kind,
            deep: mode.deep,
            workspace,
            stateFile,
            signal: controller.signal,
          });
          shown.current = data.results;
          setState({ status: "done", data });
        } catch (error) {
          if (controller.signal.aborted) return;
          shown.current = [];
          if (error instanceof DaemonUnavailable) setState({ status: "no-daemon" });
          else setState({ status: "error", message: error instanceof Error ? error.message : String(error) });
        }
      },
      mode.deep ? 700 : 150,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query, modeId, workspace, stateFile]);

  const results = state.status === "done" ? state.data.results : state.status === "loading" ? state.previous : [];
  const scope = known.names.length > 1 && switcher.current ? `[${switcher.current}] ` : "";
  const summary =
    state.status === "done"
      ? `${scope}${mode.title}: ${results.length} 件、${Math.round(state.data.elapsed_ms)} ms`
      : `${scope}${mode.title}`;
  const switchOnly = (
    <ActionPanel>
      <WorkspaceMenu switcher={switcher} />
    </ActionPanel>
  );

  return (
    <List
      isLoading={state.status === "loading"}
      isShowingDetail={results.length > 0}
      filtering={false}
      onSearchTextChange={setQuery}
      searchBarPlaceholder="探したい内容を文章やキーワードで入力"
      searchBarAccessory={
        <List.Dropdown tooltip="検索方式" storeValue onChange={setModeId}>
          {MODES.map((m) => (
            <List.Dropdown.Item key={m.id} title={m.title} value={m.id} />
          ))}
        </List.Dropdown>
      }
    >
      {state.status === "no-daemon" ? (
        <List.EmptyView
          icon={Icon.Plug}
          title="qany のデーモンが動いていません"
          description="ターミナルで qany serve を実行してから、もう一度検索してください。"
          actions={
            <ActionPanel>
              <Action.CopyToClipboard title="コマンドをコピー" content="qany serve" />
            </ActionPanel>
          }
        />
      ) : state.status === "error" ? (
        <List.EmptyView icon={Icon.Warning} title="検索できませんでした" description={state.message} />
      ) : state.status === "idle" ? (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title={`${scope}${mode.title}`}
          description={`${mode.help}\n${SCOPE}`}
          actions={switchOnly}
        />
      ) : state.status === "done" && results.length === 0 ? (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title={`${scope}一致するものはありません`}
          description={SCOPE}
          actions={switchOnly}
        />
      ) : (
        <List.Section title={summary}>
          {results.map((result) => (
            <ResultItem key={result.path} result={result} kind={mode.kind} switcher={switcher} />
          ))}
        </List.Section>
      )}
    </List>
  );
}
