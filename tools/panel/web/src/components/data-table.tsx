import {
  type ColumnDef,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp } from "lucide-react";
import { useState } from "react";
import { cn } from "../lib/cn";

export const TH =
  "whitespace-nowrap px-3 py-2 text-left text-[11px] font-semibold uppercase tracking-wide text-muted";
export const TD = "px-3 py-2 align-middle whitespace-nowrap";
export const NUM = "text-right tabular-nums";

const ARIA_SORT = { asc: "ascending", desc: "descending" } as const;

interface DataTableProps<Row> {
  label: string;
  columns: ColumnDef<Row>[];
  rows: Row[];
  /** Column ids that hold numbers: right aligned, tabular figures. */
  numeric: string[];
  empty: string;
}

export function DataTable<Row>({ label, columns, rows, numeric, empty }: DataTableProps<Row>) {
  const [sorting, setSorting] = useState<SortingState>([]);
  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });
  const align = (id: string) => numeric.includes(id) && NUM;
  return (
    <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
      <table aria-label={label} className="w-full border-collapse">
        <thead className="bg-elevated/80">
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id} className="border-b border-hairline">
              {group.headers.map(({ id, column, getContext }) => {
                const sorted = column.getIsSorted();
                const Arrow = sorted === "desc" ? ArrowDown : ArrowUp;
                return (
                  <th
                    key={id}
                    scope="col"
                    aria-sort={sorted ? ARIA_SORT[sorted] : "none"}
                    className={cn(TH, align(id))}
                  >
                    <button
                      type="button"
                      className="inline-flex min-h-7 items-center gap-1 rounded-sm hover:text-ink"
                      onClick={column.getToggleSortingHandler()}
                    >
                      {flexRender(column.columnDef.header, getContext())}
                      {sorted && <Arrow aria-hidden="true" className="size-3" />}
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
              className="relative border-b border-hairline last:border-0 transition-colors hover:bg-subtle/70"
            >
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id} className={cn(TD, align(cell.column.id))}>
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
          {rows.length === 0 && (
            <tr>
              <td colSpan={columns.length} className="px-3 py-8 text-center text-muted">
                {empty}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
