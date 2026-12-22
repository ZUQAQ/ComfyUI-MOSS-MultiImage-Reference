export const SIMPLE_MODE = "简略模式";
export const EXPERIMENTAL_MODE = "实验性模式";
export const SUBJECT = "主体";

export function isSimple(node) {
  return node?.widgets?.find(widget => widget.name === "project_mode")?.value === SIMPLE_MODE;
}
