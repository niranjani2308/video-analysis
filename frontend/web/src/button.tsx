import {ButtonHTMLAttributes} from 'react'
import {cva, type VariantProps} from 'class-variance-authority'
import {clsx} from 'clsx'
import {twMerge} from 'tailwind-merge'

const variants = cva('inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-sm font-semibold transition focus-visible:outline-2 focus-visible:outline-offset-2 disabled:cursor-not-allowed disabled:opacity-50', {
  variants: {variant: {default: 'bg-teal-800 text-white hover:bg-teal-950', outline: 'border border-stone-300 bg-white hover:bg-stone-100', ghost: 'hover:bg-stone-100'}},
  defaultVariants: {variant: 'default'},
})

export function Button({variant, className, ...props}: ButtonHTMLAttributes<HTMLButtonElement> & VariantProps<typeof variants>) {
  return <button className={twMerge(clsx(variants({variant}), className))} {...props} />
}
