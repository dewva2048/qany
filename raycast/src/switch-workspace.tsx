import { Action, ActionPanel, Icon, List, getPreferenceValues, popToRoot, showToast, Toast } from "@raycast/api";
import { useEffect, useState } from "react";
import { DaemonUnavailable, Workspaces, listWorkspaces, useWorkspace } from "./qany";

type State = { status: "loading" } | { status: "done"; listing: Workspaces } | { status: "no-daemon" } | { status: "error"; message: string };

export default function Command() {
  const { stateFile } = getPreferenceValues<{ stateFile?: string }>();
  const [state, setState] = useState<State>({ status: "loading" });

  useEffect(() => {
    listWorkspaces(stateFile)
      .then((listing) => setState({ status: "done", listing }))
      .catch((error) =>
        setState(
          error instanceof DaemonUnavailable
            ? { status: "no-daemon" }
            : { status: "error", message: error instanceof Error ? error.message : String(error) },
        ),
      );
  }, [stateFile]);

  async function choose(name: string) {
    try {
      await useWorkspace(name, stateFile);
      await showToast({ style: Toast.Style.Success, title: `既定のワークスペース: ${name}` });
      await popToRoot();
    } catch (error) {
      await showToast({
        style: Toast.Style.Failure,
        title: "切り替えられませんでした",
        message: error instanceof Error ? error.message : String(error),
      });
    }
  }

  return (
    <List isLoading={state.status === "loading"} searchBarPlaceholder="既定にするワークスペースを選ぶ">
      {state.status === "no-daemon" ? (
        <List.EmptyView
          icon={Icon.Plug}
          title="qany のデーモンが動いていません"
          description="ターミナルで qany serve を実行してから、もう一度開いてください。"
        />
      ) : state.status === "error" ? (
        <List.EmptyView icon={Icon.Warning} title="一覧を取得できませんでした" description={state.message} />
      ) : state.status === "done" ? (
        state.listing.workspaces.map((name) => (
          <List.Item
            key={name}
            title={name}
            icon={name === state.listing.default ? Icon.CheckCircle : Icon.Circle}
            accessories={name === state.listing.default ? [{ text: "既定" }] : []}
            actions={
              <ActionPanel>
                <Action title="既定にする" onAction={() => choose(name)} />
              </ActionPanel>
            }
          />
        ))
      ) : null}
    </List>
  );
}
