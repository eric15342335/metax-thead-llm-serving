import {
  type ColumnDef,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import { useState } from "react";
import { cn } from "../lib/cn";

// Headers wrap (balanced), so long metric names never force a sideways scroll.
export const TH = "px-3 py-2 text-left align-bottom font-semibold text-balance text-muted text-xs";
export const TD = "px-3 py-2.5 align-middle whitespace-nowrap";
export const NUM = "text-right tabular-nums";

const ARIA_SORT = { asc: "ascending", desc: "descending" } as const;

interface DataTableProps<Row> {
  label: string;
  columns: ColumnDef<Row>[];
  rows: Row[];
  /** Column ids that hold numbers: right aligned, tabular figures. */
  numeric: string[];
  empty: string;
  /** The column that takes the leftover width and truncates, so the table never scrolls sideways. */
  grow?: string;
}

export function DataTable<Row>(props: DataTableProps<Row>) {
  const { label, columns, rows, numeric, empty, grow } = props;
  const [sorting, setSorting] = useState<SortingState>([]);
  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });
  const align = (id: string) => cn(numeric.includes(id) && NUM, id === grow && "w-full");
  return (
    <div className="glass overflow-x-auto">
      <table aria-label={label} className="w-full border-collapse">
        <thead className="border-hairline-strong border-b bg-subtle">
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id}>
              {group.headers.map(({ id, column, getContext }) => {
                const sorted = column.getIsSorted();
                const Arrow = sorted === "desc" ? ArrowDown : sorted ? ArrowUp : ArrowUpDown;
                return (
                  <th
                    key={id}
                    scope="col"
                    aria-sort={sorted ? ARIA_SORT[sorted] : "none"}
                    className={cn(TH, align(id))}
                  >
                    <button
                      type="button"
                      className="group inline-flex min-h-8 items-center gap-1 hover:text-ink"
                      onClick={column.getToggleSortingHandler()}
                    >
                      {flexRender(column.columnDef.header, getContext())}
                      <Arrow
                        aria-hidden="true"
                        className={cn(
                          "size-3.5",
                          !sorted &&
                            "opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100",
                        )}
                      />
                    </button>
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((row) => (
            <tr
              key={row.id}
              className="relative border-hairline border-b transition-colors last:border-0 hover:bg-accent-soft"
            >
              {row.getVisibleCells().map((cell) => (
                // max-w-0 lets the grow column's cells truncate; its header still sets the minimum.
                <td
                  key={cell.id}
                  className={cn(TD, align(cell.column.id), cell.column.id === grow && "max-w-0")}
                >
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
          {rows.length === 0 && (
            <tr>
              <td colSpan={columns.length} className="px-3 py-10 text-center text-muted">
                {empty}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
